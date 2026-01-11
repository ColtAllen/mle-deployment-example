"""GCS client for blob operations."""

from pathlib import Path

from google.cloud import storage
from loguru import logger

__all__ = ["GCSClient"]


class GCSClient:
    """GCS client for blob operations.

    Encapsulates client and bucket for cleaner call sites.
    Provides consistent gs:// URI handling across upload/download operations.
    """

    def __init__(self, *, bucket: str) -> None:
        """Initialize GCS client.

        Args:
            bucket: GCS bucket name
        """
        self._client = storage.Client()
        self._bucket_name = bucket
        self._bucket = self._client.bucket(bucket)

    @property
    def client(self) -> storage.Client:
        """Underlying GCS client."""
        return self._client

    @property
    def bucket_name(self) -> str:
        """GCS bucket name."""
        return self._bucket_name

    @staticmethod
    def parse_uri(uri: str) -> tuple[str, str]:
        """Parse gs://bucket/path into (bucket, blob_path).

        Args:
            uri: GCS URI in gs://bucket/path format

        Returns:
            Tuple of (bucket_name, blob_path)

        Raises:
            ValueError: If URI doesn't start with gs://
        """
        if not uri.startswith("gs://"):
            raise ValueError(f"Invalid GCS URI: {uri}")
        parts = uri[5:].split("/", 1)
        return parts[0], parts[1] if len(parts) > 1 else ""

    def build_uri(self, blob_path: str) -> str:
        """Build gs:// URI from blob path.

        Args:
            blob_path: Path within bucket

        Returns:
            Full gs://bucket/path URI
        """
        return f"gs://{self._bucket_name}/{blob_path}"

    def download_bytes(self, *, blob_path: str) -> bytes:
        """Download blob contents as bytes.

        Args:
            blob_path: Path to blob within bucket

        Returns:
            Blob contents as bytes
        """
        blob = self._bucket.blob(blob_path)
        content: bytes = blob.download_as_bytes()
        logger.info(f"Downloaded gs://{self._bucket_name}/{blob_path}")
        return content

    def download_file(self, *, blob_path: str, local_path: str) -> None:
        """Download blob to local file.

        Args:
            blob_path: Path to blob within bucket
            local_path: Local file path to write to
        """
        blob = self._bucket.blob(blob_path)
        blob.download_to_filename(local_path)
        logger.info(f"Downloaded gs://{self._bucket_name}/{blob_path} to {local_path}")

    def upload_file(self, *, local_path: str, blob_path: str) -> str:
        """Upload local file to blob.

        Args:
            local_path: Path to local file
            blob_path: Destination path within bucket

        Returns:
            GCS URI of uploaded blob (gs://bucket/path)
        """
        blob = self._bucket.blob(blob_path)
        blob.upload_from_filename(local_path)
        uri = self.build_uri(blob_path)
        logger.info(f"Uploaded {Path(local_path).name} to {uri}")
        return uri

    def upload_string(self, *, content: str, blob_path: str) -> str:
        """Upload string content to blob.

        Args:
            content: String content to upload
            blob_path: Destination path within bucket

        Returns:
            GCS URI of uploaded blob (gs://bucket/path)
        """
        blob = self._bucket.blob(blob_path)
        blob.upload_from_string(content, content_type="text/plain")
        uri = self.build_uri(blob_path)
        logger.info(f"Uploaded string content to {uri}")
        return uri

    @classmethod
    def from_uri(cls, uri: str) -> tuple["GCSClient", str]:
        """Create client from gs:// URI.

        Convenience method for working with full URIs.

        Args:
            uri: GCS URI in gs://bucket/path format

        Returns:
            Tuple of (GCSClient instance, blob_path)
        """
        bucket, blob_path = cls.parse_uri(uri)
        return cls(bucket=bucket), blob_path
