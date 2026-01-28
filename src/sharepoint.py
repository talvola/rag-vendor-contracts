"""SharePoint document fetching using Microsoft Graph SDK.

Based on pattern from /home/erik/InfoSec-Scripts/infosec/plugin_base.py
"""

import os
import asyncio
from pathlib import Path
from typing import List, Optional
from datetime import datetime

from azure.identity import ClientSecretCredential
from msgraph import GraphServiceClient
from msgraph.generated.models.drive_item import DriveItem

import config


class SharePointClient:
    """Client for fetching documents from SharePoint using Microsoft Graph API."""

    def __init__(self):
        """Initialize the SharePoint client with Azure AD credentials."""
        self.credential = ClientSecretCredential(
            tenant_id=config.AZURE_TENANT_ID,
            client_id=config.AZURE_CLIENT_ID,
            client_secret=config.O365_SECRET
        )
        self.client = GraphServiceClient(
            credentials=self.credential,
            scopes=['https://graph.microsoft.com/.default']
        )
        self.site_id: Optional[str] = None
        self.drive_id: Optional[str] = None

    async def _get_site_id(self) -> str:
        """Get the SharePoint site ID."""
        if self.site_id:
            return self.site_id

        # Get site by path
        site = await self.client.sites.by_site_id(
            f"{config.SHAREPOINT_SITE}:{config.SHAREPOINT_SITE_PATH}"
        ).get()

        self.site_id = site.id
        print(f"Found site ID: {self.site_id}")
        return self.site_id

    async def _get_drive_id(self) -> str:
        """Get the default document library drive ID."""
        if self.drive_id:
            return self.drive_id

        site_id = await self._get_site_id()
        drives = await self.client.sites.by_site_id(site_id).drives.get()

        # Get the default "Documents" drive
        for drive in drives.value:
            if drive.name == "Documents":
                self.drive_id = drive.id
                print(f"Found drive ID: {self.drive_id}")
                return self.drive_id

        # Fallback to first drive
        if drives.value:
            self.drive_id = drives.value[0].id
            print(f"Using first drive ID: {self.drive_id}")
            return self.drive_id

        raise Exception("No drives found in the SharePoint site")

    async def _get_folder_items(self, folder_path: str) -> List[DriveItem]:
        """Get items in a folder by path."""
        drive_id = await self._get_drive_id()

        # Use path-based item access: root:/{path}:
        path_item_id = f"root:/{folder_path}:"
        items = await self.client.drives.by_drive_id(drive_id).items.by_drive_item_id(
            path_item_id
        ).children.get()

        return items.value if items and items.value else []

    async def _download_file(self, drive_id: str, item_id: str, local_path: Path) -> bool:
        """Download a file from SharePoint to a local path."""
        try:
            # Get the download URL
            item = await self.client.drives.by_drive_id(drive_id).items.by_drive_item_id(
                item_id
            ).get()

            if not item or not item.additional_data:
                print(f"Could not get download URL for item {item_id}")
                return False

            download_url = item.additional_data.get('@microsoft.graph.downloadUrl')
            if not download_url:
                print(f"No download URL available for item {item_id}")
                return False

            # Download the file
            import requests
            response = requests.get(download_url)
            response.raise_for_status()

            # Ensure parent directory exists
            local_path.parent.mkdir(parents=True, exist_ok=True)

            # Write the file
            with open(local_path, 'wb') as f:
                f.write(response.content)

            print(f"Downloaded: {local_path}")
            return True

        except Exception as e:
            print(f"Error downloading file {item_id}: {e}")
            return False

    async def download_vendor_contracts(
        self,
        output_dir: Optional[Path] = None,
        max_vendors: Optional[int] = None,
        max_files_per_vendor: Optional[int] = None,
        sort_by_date: bool = True
    ) -> dict:
        """
        Download vendor contracts from SharePoint.

        Args:
            output_dir: Directory to save documents. Defaults to config.DOCUMENTS_DIR
            max_vendors: Maximum number of vendors to process (None = all)
            max_files_per_vendor: Maximum files per vendor (None = all)
            sort_by_date: Sort vendors and files by date (most recent first)

        Returns:
            dict with download statistics and metadata
        """
        output_dir = output_dir or config.DOCUMENTS_DIR
        drive_id = await self._get_drive_id()

        stats = {
            "total_vendors": 0,
            "total_files": 0,
            "downloaded": 0,
            "failed": 0,
            "vendors": [],
            "timestamp": datetime.now().isoformat()
        }

        # Get vendor folders
        folder_path = config.SHAREPOINT_FOLDER_PATH
        print(f"Fetching vendor folders from: {folder_path}")

        vendor_folders = await self._get_folder_items(folder_path)

        # Sort vendors by last modified date (most recent first)
        if sort_by_date:
            vendor_folders = sorted(
                [v for v in vendor_folders if v.folder],
                key=lambda x: x.last_modified_date_time or datetime.min,
                reverse=True
            )
            print(f"Sorted {len(vendor_folders)} vendor folders by date (most recent first)")

        vendors_processed = 0
        for vendor_folder in vendor_folders:
            # Skip non-folder items (already filtered if sorted)
            if not sort_by_date and not vendor_folder.folder:
                continue

            # Check vendor limit
            if max_vendors and vendors_processed >= max_vendors:
                print(f"\nReached vendor limit ({max_vendors})")
                break

            vendor_name = vendor_folder.name
            modified_date = vendor_folder.last_modified_date_time
            stats["total_vendors"] += 1
            vendors_processed += 1
            vendor_stats = {"name": vendor_name, "files": [], "last_modified": str(modified_date) if modified_date else None}

            date_str = modified_date.strftime("%Y-%m-%d") if modified_date else "unknown"
            print(f"\nProcessing vendor: {vendor_name} (modified: {date_str})")

            # Get files in vendor folder
            vendor_path = f"{folder_path}/{vendor_name}"
            try:
                files = await self._get_folder_items(vendor_path)
            except Exception as e:
                print(f"Error accessing folder {vendor_path}: {e}")
                continue

            # Sort files by date (most recent first)
            if sort_by_date:
                files = sorted(
                    [f for f in files if f.file and f.name.lower().endswith('.pdf')],
                    key=lambda x: x.last_modified_date_time or datetime.min,
                    reverse=True
                )

            files_downloaded = 0
            for file_item in files:
                # Only process PDF files (already filtered if sorted)
                if not sort_by_date and (not file_item.file or not file_item.name.lower().endswith('.pdf')):
                    continue

                # Check per-vendor file limit
                if max_files_per_vendor and files_downloaded >= max_files_per_vendor:
                    break

                stats["total_files"] += 1

                # Create local path
                local_path = output_dir / vendor_name / file_item.name

                # Download the file
                success = await self._download_file(drive_id, file_item.id, local_path)

                if success:
                    stats["downloaded"] += 1
                    files_downloaded += 1
                    vendor_stats["files"].append({
                        "name": file_item.name,
                        "path": str(local_path),
                        "size": file_item.size
                    })
                else:
                    stats["failed"] += 1

            if vendor_stats["files"]:
                stats["vendors"].append(vendor_stats)

        print(f"\n{'='*50}")
        print(f"Download complete!")
        print(f"Vendors processed: {stats['total_vendors']}")
        print(f"Files found: {stats['total_files']}")
        print(f"Successfully downloaded: {stats['downloaded']}")
        print(f"Failed: {stats['failed']}")

        return stats


def download_documents(
    output_dir: Optional[Path] = None,
    max_vendors: Optional[int] = None,
    max_files_per_vendor: Optional[int] = None,
    sort_by_date: bool = True
) -> dict:
    """
    Synchronous wrapper for downloading documents.

    Args:
        output_dir: Directory to save documents
        max_vendors: Maximum number of vendors to process
        max_files_per_vendor: Maximum files per vendor
        sort_by_date: Sort by most recent first (default True)

    Returns:
        dict with download statistics
    """
    client = SharePointClient()
    return asyncio.run(client.download_vendor_contracts(
        output_dir,
        max_vendors=max_vendors,
        max_files_per_vendor=max_files_per_vendor,
        sort_by_date=sort_by_date
    ))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download vendor contracts from SharePoint")
    parser.add_argument("--max-vendors", type=int, help="Maximum vendors to process")
    parser.add_argument("--max-files", type=int, help="Maximum files per vendor")
    parser.add_argument("--alphabetical", action="store_true", help="Sort alphabetically instead of by date")
    args = parser.parse_args()

    stats = download_documents(
        max_vendors=args.max_vendors,
        max_files_per_vendor=args.max_files,
        sort_by_date=not args.alphabetical
    )
    print(f"\nDownload stats: {stats}")
