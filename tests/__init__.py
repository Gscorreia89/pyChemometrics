import os

# The synthetic datasets are not kept in the repository. Generate them before running any of the tests.
_datasets = ('classification_twoclass', 'classification_multiclass', 'regression', 'regression_multiblock')
if not all(os.path.exists(os.path.join(os.path.dirname(__file__), 'test_data', name + '.csv')) for name in _datasets):
    import tests.gen_synthetic_datasets
