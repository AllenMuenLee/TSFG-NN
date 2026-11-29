import unittest

import torch

from models import ClassicalNN, TaylorHyperNN


class ModelTests(unittest.TestCase):
    def test_models_preserve_leading_dimensions(self):
        for model_class in (ClassicalNN, TaylorHyperNN):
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
