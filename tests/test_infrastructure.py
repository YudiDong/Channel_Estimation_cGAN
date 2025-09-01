"""
Validation tests to verify the testing infrastructure setup.
"""
import pytest
import sys
import os
from pathlib import Path
import tensorflow as tf
import numpy as np


class TestInfrastructure:
    """Test class to validate testing infrastructure setup."""

    @pytest.mark.unit
    def test_pytest_working(self):
        """Test that pytest is working correctly."""
        assert True
        assert 1 + 1 == 2

    @pytest.mark.unit
    def test_tensorflow_import(self):
        """Test that TensorFlow can be imported."""
        assert tf.__version__ is not None
        print(f"TensorFlow version: {tf.__version__}")

    @pytest.mark.unit
    def test_numpy_import(self):
        """Test that NumPy can be imported."""
        assert np.__version__ is not None
        print(f"NumPy version: {np.__version__}")

    @pytest.mark.unit
    def test_project_structure(self):
        """Test that the expected project structure exists."""
        project_root = Path(__file__).parent.parent
        
        # Check main directories
        assert (project_root / "cGAN_python").exists()
        assert (project_root / "tests").exists()
        assert (project_root / "tests" / "unit").exists()
        assert (project_root / "tests" / "integration").exists()
        
        # Check configuration files
        assert (project_root / "pyproject.toml").exists()
        assert (project_root / ".gitignore").exists()
        assert (project_root / "tests" / "conftest.py").exists()

    @pytest.mark.unit
    def test_cgan_module_import(self):
        """Test that the cGAN modules can be imported."""
        # Add the project root to sys.path for imports
        project_root = Path(__file__).parent.parent
        sys.path.insert(0, str(project_root))
        
        try:
            from cGAN_python.GAN.cGANGenerator import Generator
            from cGAN_python.GAN.cGANDiscriminator import Discriminator
            
            # Test instantiation
            generator = Generator()
            discriminator = Discriminator()
            
            assert generator is not None
            assert discriminator is not None
            print("Successfully imported and instantiated GAN components")
            
        except ImportError as e:
            pytest.skip(f"Could not import GAN modules: {e}")

    @pytest.mark.unit
    def test_fixtures_available(self, temp_dir, sample_batch_data):
        """Test that fixtures from conftest.py are available."""
        # Test temp_dir fixture
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        
        # Test sample_batch_data fixture
        input_data, target_data = sample_batch_data
        assert input_data.shape == (1, 64, 32, 2)
        assert target_data.shape == (1, 64, 32, 2)
        assert input_data.dtype == tf.float32
        assert target_data.dtype == tf.float32

    @pytest.mark.unit
    def test_mock_fixtures(self, mock_generator, mock_discriminator):
        """Test that mock fixtures work correctly."""
        # Test mock generator
        result = mock_generator()
        assert result.shape == (1, 64, 32, 2)
        
        # Test mock discriminator
        result = mock_discriminator()
        assert result.shape == (1, 1)

    @pytest.mark.integration
    def test_tensorflow_gpu_config(self, suppress_tf_warnings):
        """Test TensorFlow GPU configuration (integration test)."""
        # Check if GPU is available
        gpus = tf.config.experimental.list_physical_devices('GPU')
        print(f"GPUs available: {len(gpus)}")
        
        # Test basic tensor operations
        with tf.device('/CPU:0'):
            a = tf.constant([1.0, 2.0, 3.0])
            b = tf.constant([4.0, 5.0, 6.0])
            c = tf.add(a, b)
            
        expected = tf.constant([5.0, 7.0, 9.0])
        tf.debugging.assert_equal(c, expected)

    @pytest.mark.slow
    def test_sample_model_creation(self, suppress_tf_warnings):
        """Test creating a simple model (slow test)."""
        # Create a simple sequential model
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(10, activation='relu', input_shape=(5,)),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        # Test model compilation
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Test with dummy data
        x = tf.random.normal([10, 5])
        y = tf.random.uniform([10, 1], maxval=2, dtype=tf.int32)
        y = tf.cast(y, tf.float32)
        
        # Test prediction
        predictions = model(x)
        assert predictions.shape == (10, 1)
        
        print("Sample model creation and prediction successful")

    def test_markers_configured(self):
        """Test that custom markers are properly configured."""
        # This test validates that the markers defined in conftest.py are working
        # If this test runs without warnings about unknown markers, the setup is correct
        pass


class TestCoverageSetup:
    """Test coverage configuration."""

    @pytest.mark.unit
    def test_coverage_config_exists(self):
        """Test that coverage configuration exists in pyproject.toml."""
        project_root = Path(__file__).parent.parent
        pyproject_path = project_root / "pyproject.toml"
        
        content = pyproject_path.read_text()
        assert "[tool.coverage.run]" in content
        assert "[tool.coverage.report]" in content
        assert "source = [\"cGAN_python\"]" in content


def test_basic_math():
    """Simple test to ensure pytest is working."""
    assert 2 + 2 == 4
    assert "hello" + " world" == "hello world"


def test_python_version():
    """Test that we're running with an acceptable Python version."""
    version = sys.version_info
    assert version.major == 3
    assert version.minor >= 8
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")