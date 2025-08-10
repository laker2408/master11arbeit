#!/usr/bin/env python3
"""
VGG Dataset Preparation Script
Downloads and prepares VGG affine dataset for evaluation
"""

import os
import subprocess
import urllib.request
import tarfile
import zipfile
from pathlib import Path
import shutil
import argparse

class VGGDatasetPreparator:
    """Prepare VGG dataset for evaluation"""
    
    def __init__(self, dataset_dir: str = "vgg_affine_dataset"):
        self.dataset_dir = Path(dataset_dir)
        self.dataset_dir.mkdir(exist_ok=True)
        
        # VGG dataset URLs
        self.urls = {
            'images': 'http://www.robots.ox.ac.uk/~vgg/research/affine/det_eval_files/oxford_dataset.tar.gz',
            'detectors': 'http://www.robots.ox.ac.uk/~vgg/research/affine/det_eval_files/compute_descriptors.tar.gz',
            'evaluation': 'http://www.robots.ox.ac.uk/~vgg/research/affine/det_eval_files/repeatability.tar.gz'
        }
        
        self.scenes = ['bikes', 'boat', 'graf', 'leuven', 'trees', 'ubc', 'wall', 'bark']
        
    def download_file(self, url: str, filename: str):
        """Download a file from URL"""
        filepath = self.dataset_dir / filename
        
        if filepath.exists():
            print(f"File already exists: {filepath}")
            return
            
        print(f"Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, filepath)
            print(f"Downloaded: {filepath}")
        except Exception as e:
            print(f"Error downloading {url}: {e}")
    
    def extract_archive(self, filename: str):
        """Extract tar.gz or zip archive"""
        filepath = self.dataset_dir / filename
        
        if not filepath.exists():
            print(f"File not found: {filepath}")
            return
            
        print(f"Extracting {filename}...")
        
        if filename.endswith('.tar.gz'):
            with tarfile.open(filepath, 'r:gz') as tar:
                tar.extractall(self.dataset_dir)
        elif filename.endswith('.zip'):
            with zipfile.ZipFile(filepath, 'r') as zip_ref:
                zip_ref.extractall(self.dataset_dir)
        
        print(f"Extracted: {filename}")
    
    def download_dataset(self):
        """Download VGG dataset"""
        for name, url in self.urls.items():
            filename = url.split('/')[-1]
            self.download_file(url, filename)
            self.extract_archive(filename)
    
    def run_region_detector(self, detector_name: str = 'hesaff'):
        """Run region detector on all images"""
        detector_path = self.dataset_dir / 'compute_descriptors' / detector_name
        
        if not detector_path.exists():
            print(f"Detector not found: {detector_path}")
            return
            
        # Make detector executable
        os.chmod(detector_path, 0o755)
        
        for scene in self.scenes:
            scene_path = self.dataset_dir / scene
            if not scene_path.exists():
                print(f"Scene directory not found: {scene_path}")
                continue
                
            print(f"Processing scene: {scene}")
            
            for img_num in range(1, 7):
                img_file = scene_path / f"img{img_num}.ppm"
                regions_file = scene_path / f"img{img_num}.regions"
                
                if not img_file.exists():
                    print(f"Image not found: {img_file}")
                    continue
                    
                if regions_file.exists():
                    print(f"Regions already exist: {regions_file}")
                    continue
                
                # Run detector
                try:
                    cmd = [str(detector_path), str(img_file)]
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    
                    if result.returncode == 0:
                        with open(regions_file, 'w') as f:
                            f.write(result.stdout)
                        print(f"  Generated: {regions_file}")
                    else:
                        print(f"  Error processing {img_file}: {result.stderr}")
                        
                except Exception as e:
                    print(f"  Error running detector on {img_file}: {e}")
    
    def verify_dataset(self):
        """Verify dataset is properly set up"""
        print("\nVerifying dataset...")
        
        all_good = True
        for scene in self.scenes:
            scene_path = self.dataset_dir / scene
            
            if not scene_path.exists():
                print(f"❌ Scene directory missing: {scene}")
                all_good = False
                continue
                
            print(f"✅ Scene: {scene}")
            
            for img_num in range(1, 7):
                img_file = scene_path / f"img{img_num}.ppm"
                regions_file = scene_path / f"img{img_num}.regions"
                
                if not img_file.exists():
                    print(f"  ❌ Missing image: img{img_num}.ppm")
                    all_good = False
                    
                if not regions_file.exists():
                    print(f"  ❌ Missing regions: img{img_num}.regions")
                    all_good = False
        
        if all_good:
            print("\n✅ Dataset is ready for evaluation!")
        else:
            print("\n❌ Dataset has missing files. Please check the setup.")
            
        return all_good
    
    def create_evaluation_script(self):
        """Create a convenience script for running evaluation"""
        script_content = f"""#!/bin/bash
# VGG Descriptor Evaluation Script

# Dataset path
DATASET_PATH="{self.dataset_dir.absolute()}"

# Models path
MODELS_PATH="/home/chen/projects/mymodelpth"

# Output directory
OUTPUT_DIR="evaluation_results"
mkdir -p $OUTPUT_DIR

# Run evaluation
python vgg_descriptor_evaluation.py \\
    --dataset $DATASET_PATH \\
    --models $MODELS_PATH \\
    --output $OUTPUT_DIR/results.json

echo "Evaluation complete! Results saved to $OUTPUT_DIR/"
"""
        
        script_path = self.dataset_dir / "run_evaluation.sh"
        with open(script_path, 'w') as f:
            f.write(script_content)
        
        os.chmod(script_path, 0o755)
        print(f"Created evaluation script: {script_path}")

def main():
    parser = argparse.ArgumentParser(description='Prepare VGG dataset for evaluation')
    parser.add_argument('--dataset_dir', type=str, default='vgg_affine_dataset',
                       help='Directory to store dataset')
    parser.add_argument('--detector', type=str, default='hesaff',
                       choices=['hesaff', 'haraff', 'mser'],
                       help='Region detector to use')
    parser.add_argument('--skip_download', action='store_true',
                       help='Skip downloading dataset')
    parser.add_argument('--skip_detection', action='store_true',
                       help='Skip running region detection')
    
    args = parser.parse_args()
    
    # Create preparator
    preparator = VGGDatasetPreparator(args.dataset_dir)
    
    # Download dataset
    if not args.skip_download:
        preparator.download_dataset()
    
    # Run region detection
    if not args.skip_detection:
        preparator.run_region_detector(args.detector)
    
    # Verify dataset
    preparator.verify_dataset()
    
    # Create evaluation script
    preparator.create_evaluation_script()
    
    print(f"\nDataset prepared in: {preparator.dataset_dir}")
    print("Next steps:")
    print("1. Make sure your descriptor models are in the correct format")
    print("2. Adapt the DescriptorModel class in the evaluation script")
    print("3. Run: python vgg_descriptor_evaluation.py --dataset vgg_affine_dataset --models /home/chen/projects/mymodelpth")

if __name__ == "__main__":
    main()