"""Vendored scVI 0.7.1 PyTorch core; see SOURCE.json and LICENSE."""


def load_tests(loader, tests, pattern):
    """Do not recursively import optional training dependencies during discovery."""
    return tests
