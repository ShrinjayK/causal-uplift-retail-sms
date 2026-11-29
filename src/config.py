
from pathlib import Path

# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"

# ---------------------------------------------------------------------
# Dataset paths
# ---------------------------------------------------------------------

CLIENTS_PATH = RAW_DATA_DIR / "clients.csv"
PURCHASES_PATH = RAW_DATA_DIR / "purchases.csv"
PRODUCTS_PATH = RAW_DATA_DIR / "products.csv"
UPLIFT_TRAIN_PATH = RAW_DATA_DIR / "uplift_train.csv"
UPLIFT_TEST_PATH = RAW_DATA_DIR / "uplift_test.csv"

CUSTOMER_FEATURES_PATH = PROCESSED_DATA_DIR / "customer_features"

# ---------------------------------------------------------------------
# Experiment and modeling configuration
# ---------------------------------------------------------------------

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20

REFERENCE_DATE = "2019-03-19"

# ---------------------------------------------------------------------
# Spark configuration
# ---------------------------------------------------------------------

SPARK_MASTER = "local[2]"
SPARK_DRIVER_MEMORY = "6g"
SPARK_SHUFFLE_PARTITIONS = 8
SPARK_DEFAULT_PARALLELISM = 4

SPARK_DRIVER_HOST = "127.0.0.1"
SPARK_DRIVER_BIND_ADDRESS = "127.0.0.1"
SPARK_NETTY_OPTIONS = "-Dio.netty.transport.noNative=true"

# ---------------------------------------------------------------------
# Illustrative marketing economics assumptions
# ---------------------------------------------------------------------

SMS_COST_PER_CUSTOMER = 0.05
NET_CONTRIBUTION_PER_INCREMENTAL_CONVERSION = 5.00
