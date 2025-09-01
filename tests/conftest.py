"""
Shared pytest fixtures for testing the cGAN Channel Estimation project.
"""
import os
import tempfile
import numpy as np
import tensorflow as tf
import pytest
from unittest.mock import Mock, MagicMock
from pathlib import Path


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def sample_data_file(temp_dir):
    """Create a sample .mat file for testing."""
    import scipy.io as sio
    
    # Create sample channel data
    sample_data = {
        'H': np.random.randn(64, 32, 8) + 1j * np.random.randn(64, 32, 8),
        'Y': np.random.randn(64, 32, 8) + 1j * np.random.randn(64, 32, 8),
        'noise_power': 0.1
    }
    
    mat_file = temp_dir / "test_data.mat"
    sio.savemat(str(mat_file), sample_data)
    return str(mat_file)


@pytest.fixture
def mock_tensorflow_config():
    """Mock TensorFlow configuration for testing."""
    with pytest.MonkeyPatch().context() as m:
        # Mock GPU configuration
        mock_config = MagicMock()
        mock_config.gpu_options.allow_growth = True
        m.setattr("tensorflow.compat.v1.ConfigProto", lambda: mock_config)
        m.setattr("tensorflow.compat.v1.enable_eager_execution", MagicMock())
        yield mock_config


@pytest.fixture
def sample_batch_data():
    """Generate sample batch data for testing."""
    batch_size = 1
    height, width, channels = 64, 32, 2
    
    input_data = np.random.randn(batch_size, height, width, channels).astype(np.float32)
    target_data = np.random.randn(batch_size, height, width, channels).astype(np.float32)
    
    return tf.constant(input_data), tf.constant(target_data)


@pytest.fixture
def mock_generator():
    """Create a mock generator for testing."""
    mock_gen = MagicMock()
    mock_gen.return_value = tf.random.normal([1, 64, 32, 2])
    mock_gen.trainable_variables = [tf.Variable(tf.random.normal([10, 10]))]
    return mock_gen


@pytest.fixture
def mock_discriminator():
    """Create a mock discriminator for testing."""
    mock_disc = MagicMock()
    mock_disc.return_value = tf.random.normal([1, 1])
    mock_disc.trainable_variables = [tf.Variable(tf.random.normal([10, 10]))]
    return mock_disc


@pytest.fixture
def mock_optimizers():
    """Create mock optimizers for testing."""
    mock_gen_opt = MagicMock()
    mock_disc_opt = MagicMock()
    
    mock_gen_opt.apply_gradients = MagicMock()
    mock_disc_opt.apply_gradients = MagicMock()
    
    return mock_gen_opt, mock_disc_opt


@pytest.fixture
def sample_loss_values():
    """Generate sample loss values for testing."""
    return {
        'gen_loss': tf.constant(0.5),
        'disc_loss': tf.constant(0.3),
        'l2_loss': tf.constant(0.1)
    }


@pytest.fixture(scope="session")
def test_output_dir():
    """Create a test output directory for saving test results."""
    output_dir = Path("test_outputs")
    output_dir.mkdir(exist_ok=True)
    yield output_dir
    # Cleanup after tests
    import shutil
    if output_dir.exists():
        shutil.rmtree(output_dir)


@pytest.fixture
def mock_matplotlib():
    """Mock matplotlib for testing visualization functions."""
    with pytest.MonkeyPatch().context() as m:
        mock_plt = MagicMock()
        m.setattr("matplotlib.pyplot", mock_plt)
        yield mock_plt


@pytest.fixture
def suppress_tf_warnings():
    """Suppress TensorFlow warnings during testing."""
    import logging
    tf.get_logger().setLevel(logging.ERROR)
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    yield
    # Reset after test
    tf.get_logger().setLevel(logging.INFO)
    os.environ.pop('TF_CPP_MIN_LOG_LEVEL', None)


@pytest.fixture(autouse=True)
def clean_tf_graph():
    """Automatically clean TensorFlow graph between tests."""
    yield
    tf.keras.backend.clear_session()


# Custom markers for different test categories
def pytest_configure(config):
    """Configure custom pytest markers."""
    config.addinivalue_line("markers", "unit: mark test as a unit test")
    config.addinivalue_line("markers", "integration: mark test as an integration test") 
    config.addinivalue_line("markers", "slow: mark test as slow running")