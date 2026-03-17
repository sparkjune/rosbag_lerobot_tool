import re
from pathlib import Path
import argparse

def fix_metadata(file_path):
    path = Path(file_path)
    if not path.exists():
        print(f"File not found: {path}")
        return

    content = path.read_text()

    # 1. Change version 9 to 5
    content = re.sub(r'version: 9', 'version: 5', content)

    # 2. Remove type_description_hash lines
    content = re.sub(r'\s+type_description_hash:.*\n', '\n', content)

    # 3. Simplify offered_qos_profiles
    # Matches offered_qos_profiles: followed by indented lines until the next unindented key or end of block
    # We assume the next key is at the same indentation level (8 spaces) or less.
    # The offered_qos_profiles block starts with 8 spaces indentation.
    # The list items start with 10 spaces.
    
    # A safer approach:
    # Find "offered_qos_profiles:" and replace the whole list structure with "offered_qos_profiles: ''"
    # The list structure consists of lines starting with more than 8 spaces.
    
    lines = content.splitlines()
    new_lines = []
    skip = False
    
    for line in lines:
        if 'offered_qos_profiles:' in line:
            # Keep the indentation
            indent = line.find('offered_qos_profiles:')
            new_lines.append(line[:indent] + "offered_qos_profiles: \"\"")
            skip = True
            continue
        
        if skip:
            # If the line is indented more than the key, it's part of the value
            # The key "offered_qos_profiles" is usually at 8 spaces.
            # The values are at 10+ spaces.
            # The next key "type_description_hash" (which we removed) or "name" (next topic) would be at 8 spaces.
            # So we stop skipping when we see a line with indentation <= 8 (and not empty)
            stripped = line.lstrip()
            if not stripped:
                continue
            current_indent = len(line) - len(stripped)
            if current_indent <= 8:
                skip = False
                new_lines.append(line)
            # else: continue skipping
        else:
            new_lines.append(line)

    new_content = '\n'.join(new_lines)
    
    # Write back
    path.write_text(new_content)
    print(f"Fixed metadata file: {path}")

def main():
    parser = argparse.ArgumentParser(description="Fix metadata in ROS bag files.")
    parser.add_argument("--bag", required=True, help="Path to the bag metadata file.")
    args = parser.parse_args()

    fix_metadata(args.bag)

if __name__ == "__main__":
    main()
