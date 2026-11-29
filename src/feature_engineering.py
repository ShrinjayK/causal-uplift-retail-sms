
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def aggregate_transactions(purchases: DataFrame) -> DataFrame:
    """Aggregate purchase line items into customer transactions."""

    return (
        purchases
        .groupBy("client_id", "transaction_id")
        .agg(
            F.min("transaction_datetime").alias("transaction_datetime"),
            F.max("purchase_sum").alias("transaction_value"),
            F.count("*").alias("line_item_count"),
            F.sum("product_quantity").alias("total_quantity"),
            F.sum("regular_points_received").alias("regular_points_received"),
            F.sum("express_points_received").alias("express_points_received"),
            F.sum("regular_points_spent").alias("regular_points_spent"),
            F.sum("express_points_spent").alias("express_points_spent"),
            F.sum("trn_sum_from_iss").alias("trn_sum_from_iss"),
            F.sum("trn_sum_from_red").alias("trn_sum_from_red"),
            F.countDistinct("store_id").alias("store_count"),
        )
    )


def build_customer_rfm_features(transactions: DataFrame) -> DataFrame:
    """Build customer-level transaction and RFM features."""

    reference_date = F.to_date(F.lit("2019-03-19"))

    return (
        transactions
        .groupBy("client_id")
        .agg(
            F.count("*").alias("frequency"),
            F.sum("transaction_value").alias("monetary"),
            F.avg("transaction_value").alias("avg_transaction_value"),
            F.max("transaction_value").alias("max_transaction_value"),
            F.stddev("transaction_value").alias("std_transaction_value"),
            F.sum("total_quantity").alias("total_quantity"),
            F.avg("total_quantity").alias("avg_quantity_per_transaction"),
            F.sum("line_item_count").alias("total_line_items"),
            F.avg("line_item_count").alias("avg_line_items_per_transaction"),
            F.min("transaction_datetime").alias("first_purchase_date"),
            F.max("transaction_datetime").alias("last_purchase_date"),
            F.countDistinct(F.to_date("transaction_datetime")).alias(
                "active_purchase_days"
            ),
        )
        .withColumn(
            "recency_days",
            F.datediff(reference_date, F.to_date("last_purchase_date")),
        )
        .withColumn(
            "customer_history_days",
            F.datediff(reference_date, F.to_date("first_purchase_date")),
        )
        .withColumn(
            "std_transaction_value",
            F.coalesce(F.col("std_transaction_value"), F.lit(0.0)),
        )
    )


def build_demographic_features(clients: DataFrame) -> DataFrame:
    """Clean demographics and create pre-treatment customer attributes."""

    reference_date = F.to_date(F.lit("2019-03-19"))
    reference_cutoff = F.lit("2019-03-20").cast("timestamp")

    cleaned = (
        clients
        .withColumn("age", F.col("age").cast("double"))
        .withColumn(
            "age_invalid_flag",
            F.when(
                F.col("age").isNull()
                | (F.col("age") < 18)
                | (F.col("age") > 100),
                1,
            ).otherwise(0),
        )
        .withColumn(
            "age",
            F.when(
                (F.col("age") >= 18) & (F.col("age") <= 100),
                F.col("age"),
            ),
        )
        .withColumn(
            "gender",
            F.when(
                F.col("gender").isNull() | (F.trim(F.col("gender")) == ""),
                "U",
            ).otherwise(F.col("gender")),
        )
        .withColumn(
            "first_issue_date",
            F.to_timestamp("first_issue_date"),
        )
        .withColumn(
            "first_redeem_date",
            F.to_timestamp("first_redeem_date"),
        )
    )

    return (
        cleaned
        .withColumn(
            "has_redeemed_before",
            F.when(
                F.col("first_redeem_date").isNotNull()
                & (F.col("first_redeem_date") < reference_cutoff),
                1,
            ).otherwise(0),
        )
        .withColumn(
            "days_since_first_issue",
            F.datediff(reference_date, F.to_date("first_issue_date")),
        )
        .withColumn(
            "days_since_first_redeem",
            F.when(
                F.col("first_redeem_date") < reference_cutoff,
                F.datediff(
                    reference_date,
                    F.to_date("first_redeem_date"),
                ),
            ),
        )
        .select(
            "client_id",
            "age",
            "gender",
            "first_issue_date",
            "first_redeem_date",
            "age_invalid_flag",
            "has_redeemed_before",
            "days_since_first_issue",
            "days_since_first_redeem",
        )
    )


def build_store_features(purchases: DataFrame) -> DataFrame:
    """Build customer-level store diversity features."""

    return (
        purchases
        .groupBy("client_id")
        .agg(
            F.countDistinct("store_id").alias("distinct_stores")
        )
    )


def build_product_features(
    purchases: DataFrame,
    products: DataFrame,
) -> DataFrame:
    """Build customer-level product, brand, vendor and category features."""

    product_attributes = products.select(
        "product_id",
        "level_1",
        "brand_id",
        "vendor_id",
        F.col("is_own_trademark").cast("int").alias("is_own_trademark"),
        F.col("is_alcohol").cast("int").alias("is_alcohol"),
    )

    product_purchases = (
        purchases
        .select("client_id", "product_id", "product_quantity")
        .join(product_attributes, on="product_id", how="left")
    )

    features = (
        product_purchases
        .groupBy("client_id")
        .agg(
            F.countDistinct("product_id").alias("distinct_products"),
            F.countDistinct("brand_id").alias("distinct_brands"),
            F.countDistinct("vendor_id").alias("distinct_vendors"),
            F.sum("product_quantity").alias("product_feature_quantity"),
            F.sum(
                F.when(
                    F.col("is_own_trademark") == 1,
                    F.col("product_quantity"),
                ).otherwise(0)
            ).alias("own_brand_quantity"),
            F.sum(
                F.when(
                    F.col("is_alcohol") == 1,
                    F.col("product_quantity"),
                ).otherwise(0)
            ).alias("alcohol_quantity"),
            F.countDistinct("level_1").alias("distinct_level_1_categories"),
        )
    )

    return (
        features
        .withColumn(
            "own_brand_quantity_share",
            F.when(
                F.col("product_feature_quantity") > 0,
                F.col("own_brand_quantity") / F.col("product_feature_quantity"),
            ).otherwise(0.0),
        )
        .withColumn(
            "alcohol_quantity_share",
            F.when(
                F.col("product_feature_quantity") > 0,
                F.col("alcohol_quantity") / F.col("product_feature_quantity"),
            ).otherwise(0.0),
        )
    )


def combine_customer_features(
    rfm_features: DataFrame,
    demographic_features: DataFrame,
    store_features: DataFrame,
    product_features: DataFrame,
) -> DataFrame:
    """Combine customer-level feature tables into one dataset."""

    return (
        rfm_features
        .join(demographic_features, on="client_id", how="left")
        .join(store_features, on="client_id", how="left")
        .join(product_features, on="client_id", how="left")
    )
    
def finalize_customer_features(customer_features: DataFrame) -> DataFrame:
    """Apply final null handling to the combined customer feature table."""

    return (
        customer_features
        .withColumn(
            "std_transaction_value",
            F.coalesce(F.col("std_transaction_value"), F.lit(0.0)),
        )
        .withColumn(
            "own_brand_quantity_share",
            F.coalesce(F.col("own_brand_quantity_share"), F.lit(0.0)),
        )
        .withColumn(
            "alcohol_quantity_share",
            F.coalesce(F.col("alcohol_quantity_share"), F.lit(0.0)),
        )
    )