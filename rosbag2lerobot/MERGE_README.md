# LeRobot Dataset Merger

Tools to merge multiple LeRobot datasets into a single unified dataset.

## Files

- `merge_lerobot_datasets.py` - Main merger class (can be used as a library)
- `merge_datasets_cli.py` - Command-line interface for easy merging

## Quick Start

### Method 1: Using the CLI (Easiest)

```bash
# Make the CLI executable
chmod +x merge_datasets_cli.py

# Merge two or more datasets
python merge_datasets_cli.py \
    --datasets /path/to/dataset1/repo_id1 /path/to/dataset2/repo_id2 \
    --output /path/to/output \
    --repo-id merged_dataset \
    --robot CR100 \
    --fps 30
```

### Method 2: Using Python Script

Edit the `main()` function in `merge_lerobot_datasets.py`:

```python
# Modify these paths to your actual dataset locations
dataset_paths = [
    "/home/yjh/workspace/dataset_space/lerobot_v21/dataset1/cr100_open_door",
    "/home/yjh/workspace/dataset_space/lerobot_v21/dataset2/cr100_close_door",
]

output_dir = "/home/yjh/workspace/dataset_space/lerobot_v21/merged"
merged_repo_id = "cr100_all_tasks"
```

Then run:

```bash
python merge_lerobot_datasets.py
```

### Method 3: Import as a Library

```python
from merge_lerobot_datasets import LeRobotDatasetMerger

merger = LeRobotDatasetMerger(
    dataset_paths=[
        "/path/to/dataset1",
        "/path/to/dataset2",
        "/path/to/dataset3",
    ],
    output_dir="/path/to/output",
    merged_repo_id="merged_dataset",
    robot_type="CR100",
    fps=30,
    task_description="Combined tasks",  # Optional
    verbose=True
)

merged_dataset = merger.merge()
```

## CLI Arguments

| Argument | Short | Required | Description |
|----------|-------|----------|-------------|
| `--datasets` | `-d` | Yes | Space-separated paths to datasets to merge (at least 2) |
| `--output` | `-o` | Yes | Output directory for merged dataset |
| `--repo-id` | `-r` | Yes | Repository ID for the merged dataset |
| `--robot` | | No | Robot type (default: CR100) |
| `--fps` | | No | Frames per second (default: 30) |
| `--task` | | No | Task description (optional, uses first dataset's task if not specified) |
| `--quiet` | `-q` | No | Suppress verbose output |

## Examples

### Example 1: Merge Two Datasets

```bash
python merge_datasets_cli.py \
    --datasets \
        /home/yjh/workspace/dataset_space/lerobot_v21/data_set_open_black_handler/cr100_open_door \
        /home/yjh/workspace/dataset_space/lerobot_v21/data_set_close_door/cr100_close_door \
    --output /home/yjh/workspace/dataset_space/lerobot_v21/merged \
    --repo-id cr100_door_operations
```

### Example 2: Merge Multiple Datasets with Custom Task

```bash
python merge_datasets_cli.py \
    --datasets \
        /data/task1/repo1 \
        /data/task2/repo2 \
        /data/task3/repo3 \
    --output /data/all_tasks \
    --repo-id all_robot_tasks \
    --robot CR100 \
    --fps 30 \
    --task "Combined robot manipulation tasks"
```

### Example 3: Merge Quietly (Less Output)

```bash
python merge_datasets_cli.py \
    --datasets /data/ds1/repo1 /data/ds2/repo2 \
    --output /data/merged \
    --repo-id merged \
    --quiet
```

## How It Works

The merger:

1. **Loads** all specified lerobot datasets from disk
2. **Validates** that datasets have compatible features (action/observation shapes, image dimensions, etc.)
3. **Creates** a new empty lerobot dataset with the specified repo_id
4. **Copies** all episodes and frames from each source dataset into the new merged dataset
5. **Saves** the merged dataset to the output directory

## Dataset Structure

Each lerobot dataset should have this structure:
```
dataset_path/
├── repo_id/
│   ├── data/
│   ├── meta/
│   ├── videos/
│   └── ...
```

When merging, provide the full path to the `repo_id` directory.

## Features Preserved

The merger preserves:
- ✓ All episodes from all datasets
- ✓ All frames with their exact data
- ✓ Actions and observations
- ✓ Images (all camera views)
- ✓ Task descriptions (can be overridden)
- ✓ Episode ordering (episodes from dataset1, then dataset2, etc.)

## Notes

- All datasets must have compatible features (same action/observation dimensions)
- If FPS differs between datasets, a warning is shown but merging continues
- Episodes are added in order: all episodes from dataset1, then dataset2, etc.
- The merged dataset gets new episode indices (0, 1, 2, ...)
- Original datasets are NOT modified - only the new merged dataset is created

## Troubleshooting

### Error: "Dataset path does not exist"
- Check that you're providing the full path to the dataset directory
- Verify the path exists: `ls -la /path/to/dataset`

### Error: "At least 2 datasets are required"
- You must provide at least 2 datasets to merge
- Use `--datasets path1 path2` with space between paths

### Warning: "Different features"
- Your datasets have different action/observation shapes
- The merger will try to continue but may fail
- Ensure all datasets come from the same robot configuration

### Out of Memory
- Merging large datasets requires significant memory
- Try merging in smaller batches
- Close other programs to free up RAM
