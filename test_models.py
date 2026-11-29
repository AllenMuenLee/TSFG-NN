import json
import unittest

import torch

from activation_network import activation_network_parameters
from models import ActivationNetwork, ClassicalNN, TaylorHyperNN, count_parameters


class ModelTests(unittest.TestCase):
    def test_models_preserve_leading_dimensions(self):
        for model_class in (ClassicalNN, TaylorHyperNN, ActivationNetwork):
            with self.subTest(model=model_class.__name__):
                model = model_class(input_dim=2, output_dim=3)
                self.assertEqual(model(torch.zeros(2)).shape, (3,))
                self.assertEqual(model(torch.zeros(4, 5, 2)).shape, (4, 5, 3))

    def test_taylor_predictions_and_gradients_match_explicit_powers(self):
        torch.manual_seed(42)
        model = TaylorHyperNN(input_dim=2, output_dim=3, hidden_dim=4).double()
        inputs = torch.tensor(
            [[0.6, -0.4], [-0.2, 0.7]], dtype=torch.float64, requires_grad=True
        )
        self.assertEqual(model.hyper_model(inputs).shape, (2, 100))
        coefficients = model.hyper_model(inputs).reshape(2, 5, 20)
        degrees = torch.arange(20)
        transformed_inputs = (coefficients[:, :2] * inputs[..., None] ** degrees).sum(
            -1
        )
        raw_outputs = model.predictor(transformed_inputs)
        expected = (coefficients[:, 2:] * raw_outputs[..., None] ** degrees).sum(-1)
        actual = model(inputs)
        torch.testing.assert_close(actual, expected)

        variables = (inputs, *model.parameters())
        actual_gradients = torch.autograd.grad(actual.square().mean(), variables)
        expected_gradients = torch.autograd.grad(expected.square().mean(), variables)
        for actual_gradient, expected_gradient in zip(
            actual_gradients, expected_gradients, strict=True
        ):
            self.assertGreater(actual_gradient.norm().item(), 0)
            torch.testing.assert_close(actual_gradient, expected_gradient)

    def test_variant_slot_layouts_and_exponential_gradients(self):
        cases = (
            ({"correction": "additive"}, 18, 20),
            ({"correction": "multiplicative"}, 19, 20),
            ({"polynomial_degree": 5, "correction": "additive"}, 6, 8),
            ({"polynomial_degree": 5, "correction": "multiplicative"}, 6, 7),
            ({"polynomial_degree": 10}, 11, 11),
            ({"polynomial_degree": 5}, 6, 6),
            ({"polynomial_degree": 3}, 4, 4),
            ({"polynomial_degree": 2}, 3, 3),
            ({"polynomial_degree": 1}, 2, 2),
        )
        for options, polynomial_terms, slots in cases:
            with self.subTest(options=options):
                model = TaylorHyperNN(2, 1, **options).double()
                self.assertEqual(
                    model.hyper_model(torch.zeros(2).double()).numel(), 3 * slots
                )
                values = torch.tensor([0.4, -0.6], dtype=torch.float64)
                coefficients = (
                    torch.linspace(0.05, 0.25, 2 * slots, dtype=torch.float64)
                    .reshape(2, slots)
                    .requires_grad_()
                )
                powers = values[:, None] ** torch.arange(polynomial_terms)
                expected = (coefficients[:, :polynomial_terms] * powers).sum(-1)
                if options.get("correction") == "additive":
                    expected = (
                        expected
                        + coefficients[:, -2] * (values * coefficients[:, -1]).exp()
                    )
                if options.get("correction") == "multiplicative":
                    expected = expected * (values * coefficients[:, -1]).exp()
                actual = model._transform(values, coefficients)
                torch.testing.assert_close(actual, expected)
                (gradient,) = torch.autograd.grad(actual.sum(), coefficients)
                (expected_gradient,) = torch.autograd.grad(expected.sum(), coefficients)
                torch.testing.assert_close(gradient, expected_gradient)
                self.assertTrue((gradient != 0).all())

    def test_activation_network_matches_paper_equations(self):
        torch.manual_seed(0)
        model = ActivationNetwork(2, 1, (4, 3)).double()
        inputs = torch.rand(5, 2, dtype=torch.float64)
        hidden = inputs
        for layer in list(model)[:-1]:
            u = hidden @ layer.linear.weight.T  # eq. (1), no bias
            weights = layer.activation_network.weight.view(layer.output_dim, 6, -1)
            bias = layer.activation_network.bias.view(-1, 6)
            a = torch.einsum("ikj,nj->nik", weights, u) + bias  # eq. (2), per node
            hidden = (a * u[..., None] ** torch.arange(6)).sum(-1)  # eq. (3)
        expected = model[-1](hidden)
        torch.testing.assert_close(model(inputs), expected)
        self.assertEqual(
            count_parameters(model), activation_network_parameters(2, 1, (4, 3))
        )
        model(inputs).sum().backward()
        for layer in list(model)[:-1]:
            self.assertTrue(layer.activation_network.weight.grad.abs().sum() > 0)

    def test_taylor_order_growth_preserves_function_and_hidden_layers(self):
        torch.manual_seed(0)
        for correction in (None, "additive"):
            with self.subTest(correction=correction):
                model = TaylorHyperNN(
                    2, 1, 8, 6, hyper_second_hidden_dim=5,
                    polynomial_degree=3, correction=correction,
                ).double()
                with torch.no_grad():
                    model.hyper_model[-1].weight.normal_()
                inputs = torch.rand(7, 2, dtype=torch.float64)
                before = model(inputs)
                hidden = {
                    k: v.clone()
                    for k, v in model.state_dict().items()
                    if not k.startswith("hyper_model.4.")
                }
                old_head = model.hyper_model[-1].weight.clone()
                model.set_order(5)
                self.assertEqual(model.order, 5)
                self.assertEqual(model.hyper_model[-1].out_features, 3 * model.num_coefficients)
                torch.testing.assert_close(model(inputs), before)
                for key, value in hidden.items():
                    torch.testing.assert_close(model.state_dict()[key], value)
                model.set_order(3)
                torch.testing.assert_close(model.hyper_model[-1].weight, old_head)

    def test_progressive_training_grows_order_and_keeps_adam_state(self):
        import tempfile
        from pathlib import Path

        from phase1_benchmark.training import change_order, should_grow

        torch.manual_seed(0)
        model = TaylorHyperNN(2, 1, 8, 6, hyper_second_hidden_dim=5, polynomial_degree=3)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        model(torch.rand(4, 2)).square().mean().backward()
        optimizer.step()
        old = model.hyper_model[-1].weight
        avg = optimizer.state[old]["exp_avg"].clone()
        change_order(model, optimizer, 4)
        new = model.hyper_model[-1].weight
        self.assertNotIn(old, optimizer.state)
        state = optimizer.state[new]["exp_avg"].view(3, 5, -1)
        torch.testing.assert_close(state[:, :4], avg.view(3, 4, -1))
        self.assertTrue((state[:, 4] == 0).all())
        self.assertTrue(any(item is new for item in optimizer.param_groups[0]["params"]))
        model(torch.rand(4, 2)).square().mean().backward()
        optimizer.step()

        growth = dict(starting_order=3, delta=1, max_order=10, patience=5)
        flat = [dict(train_loss=1.0) for _ in range(6)]
        self.assertTrue(should_grow(flat, growth, 3, 0))
        self.assertFalse(should_grow(flat[:5], growth, 3, 0))
        self.assertFalse(should_grow(flat, growth, 3, 2))
        self.assertFalse(should_grow(flat, growth, 10, 0))
        falling = [dict(train_loss=1.0 - 0.1 * i) for i in range(6)]
        self.assertFalse(should_grow(falling, growth, 3, 0))

        from phase1_benchmark.training import fit

        x = torch.rand(64, 2, dtype=torch.float64)
        data = (x, x.sum(1, keepdim=True))
        loss = lambda p, y: (p - y).square().mean()
        growth = dict(starting_order=3, delta=2, max_order=6, patience=1)
        with tempfile.TemporaryDirectory() as directory:
            model = TaylorHyperNN(2, 1, 4, 4, hyper_second_hidden_dim=3, polynomial_degree=3).double()
            result = fit(model, data, data, loss, 0, Path(directory), "cpu",
                         torch.float64, 12, patience=None, growth=growth)
            self.assertEqual(result["initial_order"], 3)
            self.assertIn(result["final_order"], (3, 5, 6))
            self.assertEqual(model.order, result["best_order"])
            history = json.loads(
                (Path(directory) / "history.json").read_text()
            )
            self.assertEqual([row["order"] for row in history][0], 3)
