#!/usr/bin/env python3
"""Test SharePoint connectivity using Microsoft Graph SDK."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from azure.identity import ClientSecretCredential
from msgraph import GraphServiceClient

import config


async def test_connection():
    """Test basic SharePoint connectivity."""
    print("=" * 60)
    print("SharePoint Connection Test")
    print("=" * 60)

    # Check credentials are loaded
    print("\n1. Checking credentials...")
    if not config.AZURE_TENANT_ID:
        print("   ERROR: AZURE_TENANT_ID not set")
        return False
    if not config.AZURE_CLIENT_ID:
        print("   ERROR: AZURE_CLIENT_ID not set")
        return False
    if not config.O365_SECRET:
        print("   ERROR: O365_SECRET not set")
        return False
    print(f"   Tenant ID: {config.AZURE_TENANT_ID[:8]}...")
    print(f"   Client ID: {config.AZURE_CLIENT_ID[:8]}...")
    print("   Credentials OK")

    # Create client
    print("\n2. Creating Graph client...")
    try:
        credential = ClientSecretCredential(
            tenant_id=config.AZURE_TENANT_ID,
            client_id=config.AZURE_CLIENT_ID,
            client_secret=config.O365_SECRET
        )
        client = GraphServiceClient(
            credentials=credential,
            scopes=['https://graph.microsoft.com/.default']
        )
        print("   Client created OK")
    except Exception as e:
        print(f"   ERROR creating client: {e}")
        return False

    # Test: Get site
    print("\n3. Accessing SharePoint site...")
    site_path = f"{config.SHAREPOINT_SITE}:{config.SHAREPOINT_SITE_PATH}"
    print(f"   Site: {site_path}")
    try:
        site = await client.sites.by_site_id(site_path).get()
        print(f"   Site Name: {site.display_name}")
        print(f"   Site ID: {site.id}")
    except Exception as e:
        print(f"   ERROR accessing site: {e}")
        return False

    # Test: Get drives
    print("\n4. Listing document libraries...")
    try:
        drives = await client.sites.by_site_id(site.id).drives.get()
        for drive in drives.value:
            print(f"   - {drive.name} (ID: {drive.id[:20]}...)")

        # Find Documents drive
        doc_drive = next((d for d in drives.value if d.name == "Documents"), drives.value[0])
        print(f"\n   Using drive: {doc_drive.name}")
    except Exception as e:
        print(f"   ERROR listing drives: {e}")
        return False

    # Test: Access vendor contracts folder
    print("\n5. Accessing Vendor contracts folder...")
    folder_path = config.SHAREPOINT_FOLDER_PATH
    print(f"   Path: {folder_path}")
    try:
        # Use the path-based item access: root:/{path}:
        path_item_id = f"root:/{folder_path}:"
        items = await client.drives.by_drive_id(doc_drive.id).items.by_drive_item_id(
            path_item_id
        ).children.get()

        if items and items.value:
            print(f"\n   Found {len(items.value)} items:")
            for item in items.value[:10]:  # Show first 10
                item_type = "📁" if item.folder else "📄"
                print(f"   {item_type} {item.name}")
            if len(items.value) > 10:
                print(f"   ... and {len(items.value) - 10} more")
        else:
            print("   Folder is empty or not accessible")
    except Exception as e:
        print(f"   ERROR accessing folder: {e}")
        return False

    print("\n" + "=" * 60)
    print("SUCCESS: SharePoint connection is working!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = asyncio.run(test_connection())
    sys.exit(0 if success else 1)
