import bonsax


class TestPackage:
    def test_version(self):
        """The installed package reports a version string."""
        assert isinstance(bonsax.__version__, str)

    def test_exports_exist(self):
        """Every name in `__all__` is defined on the package."""
        assert all(hasattr(bonsax, name) for name in bonsax.__all__)
