"""Entry point for data simulation Cloud Run Job."""

import argparse
import sys
from datetime import datetime, timezone

from google.cloud import bigquery
from loguru import logger

from src.config import Settings
from src.data_sim.corruption import CorruptionConfig, DataCorruptor
from src.data_sim.generator import DataGenerator, GeneratorConfig


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic customer group data with optional corruption"
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=1000,
        help="Number of samples to generate (default: 1000)",
    )
    parser.add_argument(
        "--corruption-rate",
        type=float,
        default=0.30,
        help="Rate of spurious data injection (default: 0.30)",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Random seed (default: timestamp-based)",
    )
    parser.add_argument(
        "--output-table",
        type=str,
        default=None,
        help="BigQuery table to write to (default: from config)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate data but don't write to BigQuery",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing table (default: replace)",
    )

    return parser.parse_args()


def main() -> int:
    """
    Main entry point for data simulation job.

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    args = parse_args()

    # Configure logging
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level="INFO",
    )

    logger.info("Starting data simulation job")
    logger.info(f"Parameters: n_samples={args.n_samples}, corruption_rate={args.corruption_rate}")

    # Generate random seed if not provided
    random_seed = args.random_seed
    if random_seed is None:
        random_seed = int(datetime.now(timezone.utc).timestamp()) % (2**31)
        logger.info(f"Generated random seed: {random_seed}")

    try:
        # Initialize generator
        gen_config = GeneratorConfig(
            n_samples=args.n_samples,
            random_seed=random_seed,
        )
        generator = DataGenerator(gen_config)

        # Generate clean data
        logger.info("Generating synthetic data...")
        df = generator.generate()
        logger.info(f"Generated {len(df)} clean rows")

        # Apply corruption
        if args.corruption_rate > 0:
            corrupt_config = CorruptionConfig(
                corruption_rate=args.corruption_rate,
                random_seed=random_seed + 1,  # Different seed for corruption
            )
            corruptor = DataCorruptor(corrupt_config)

            logger.info(f"Applying {args.corruption_rate:.0%} corruption rate...")
            df = corruptor.corrupt(df)

            n_spurious = df["is_spurious"].sum()
            logger.info(f"Injected {n_spurious} spurious rows ({n_spurious/len(df):.1%})")

        # Add metadata columns
        df["generated_at"] = datetime.now(timezone.utc)
        df["generation_seed"] = random_seed

        if args.dry_run:
            logger.info("Dry run mode - skipping BigQuery write")
            logger.info(f"Sample data:\n{df.head()}")
            logger.info(f"Data types:\n{df.dtypes}")
            logger.info(f"Spurious distribution:\n{df['is_spurious'].value_counts()}")
            logger.info(f"Target distribution:\n{df['target'].value_counts()}")
            return 0

        # Load settings and write to BigQuery
        settings = Settings()
        output_table = args.output_table or f"{settings.gcp_project}.raw.customer_groups"

        logger.info(f"Writing to BigQuery table: {output_table}")

        client = bigquery.Client(project=settings.gcp_project)

        # Configure job
        job_config = bigquery.LoadJobConfig(
            write_disposition=(
                bigquery.WriteDisposition.WRITE_APPEND
                if args.append
                else bigquery.WriteDisposition.WRITE_TRUNCATE
            ),
            schema_update_options=[
                bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION,
            ],
        )

        # Load data
        job = client.load_table_from_dataframe(
            df,
            output_table,
            job_config=job_config,
        )

        # Wait for completion
        job.result()

        logger.info(f"Successfully loaded {len(df)} rows to {output_table}")
        return 0

    except Exception as e:
        logger.exception(f"Data simulation job failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
