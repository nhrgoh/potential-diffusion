#!/usr/bin/env python3
"""
Show actual directory structure to debug the issue.
"""

import os
from pathlib import Path

def show_directory_tree(path, prefix="", max_depth=3, current_depth=0):
    """Show directory tree structure."""
    if current_depth > max_depth:
        return
    
    path = Path(path)
    if not path.exists():
        return
    
    items = list(path.iterdir())
    items.sort(key=lambda x: (x.is_file(), x.name.lower()))
    
    for i, item in enumerate(items):
        is_last = i == len(items) - 1
        current_prefix = "└── " if is_last else "├── "
        
        if item.is_dir():
            print(f"{prefix}{current_prefix}{item.name}/")
            # Recurse into subdirectories
            extension = "    " if is_last else "│   "
            show_directory_tree(item, prefix + extension, max_depth, current_depth + 1)
        else:
            size = item.stat().st_size if item.exists() else 0
            print(f"{prefix}{current_prefix}{item.name} ({size} bytes)")

def main():
    print("📁 CURRENT DIRECTORY STRUCTURE")
    print("=" * 50)
    
    cwd = Path.cwd()
    print(f"Current directory: {cwd}")
    print(f"Absolute path: {cwd.resolve()}")
    
    print(f"\nContents:")
    show_directory_tree(".", max_depth=2)
    
    print(f"\n🔍 LOOKING FOR SIMULATOR...")
    
    # Check various possible locations
    possible_locations = [
        "./simulator",
        "../simulator", 
        "../../simulator",
        "./potential_diffusion/simulator",
        "../potential_diffusion/simulator"
    ]
    
    print("\nChecking possible simulator locations:")
    for location in possible_locations:
        path = Path(location)
        exists = path.exists()
        if exists and path.is_dir():
            num_files = len(list(path.rglob("*")))
            print(f"  ✅ {location} (exists, {num_files} total files)")
            
            # Check if it has core directory
            core_path = path / "core"
            if core_path.exists():
                core_files = list(core_path.glob("*.py"))
                print(f"     └── core/ ({len(core_files)} .py files)")
                for py_file in core_files:
                    print(f"         └── {py_file.name}")
        else:
            print(f"  ❌ {location} (not found)")
    
    print(f"\n🔍 LOOKING FOR SPECIFIC FILES...")
    
    # Search for specific files
    search_files = ["geometry.py", "config.py", "dynamics.py"]
    for filename in search_files:
        print(f"\nSearching for {filename}:")
        matches = list(Path(".").rglob(filename))
        if matches:
            for match in matches:
                size = match.stat().st_size
                print(f"  ✅ {match} ({size} bytes)")
        else:
            print(f"  ❌ {filename} not found anywhere")

if __name__ == "__main__":
    main()