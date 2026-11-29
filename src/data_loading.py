
from pathlib import Path

from pyspark.sql import SparkSession, DataFrame

from src.config import (
    SPARK_MASTER,
    SPARK_DRIVER_MEMORY,
    SPARK_SHUFFLE_PARTITIONS,
    SPARK_DEFAULT_PARALLELISM,
    SPARK_DRIVER_HOST,
    SPARK_DRIVER_BIND_ADDRESS,
    SPARK_NETTY_OPTIONS,
)


def create_spark_session(
    app_name: str = "CausalUpliftRetailSMS",
) -> SparkSession:
    """
    Create a local Spark session using the project configuration.
    """

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master(SPARK_MASTER)
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        .config("spark.sql.shuffle.partitions", SPARK_SHUFFLE_PARTITIONS)
        .config("spark.default.parallelism", SPARK_DEFAULT_PARALLELISM)
        .config("spark.driver.host", SPARK_DRIVER_HOST)
        .config("spark.driver.bindAddress", SPARK_DRIVER_BIND_ADDRESS)
        .config(
            "spark.driver.extraJavaOptions",
            SPARK_NETTY_OPTIONS,
        )
        .config(
            "spark.executor.extraJavaOptions",
            SPARK_NETTY_OPTIONS,
        )
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    return spark


def read_csv(
    spark: SparkSession,
    path: str | Path,
) -> DataFrame:
    """
    Read a CSV file into a Spark DataFrame.

    Schema inference is disabled to avoid unnecessary scans
    and ensure column types are explicitly controlled later.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    return (
        spark.read
        .option("header", True)
        .option("inferSchema", False)
        .csv(str(path))
    )


def read_parquet(
    spark: SparkSession,
    path: str | Path,
) -> DataFrame:
    """
    Read a Parquet dataset into a Spark DataFrame.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Parquet dataset not found: {path}")

    return spark.read.parquet(str(path))
