#!/usr/bin/env python3
"""
Create a small demonstration file for testing ICM evaluation.
Uses first 8 examples from training data with their true labels.
"""

import json
from pathlib import Path

def main():
    # Load training data
    train_file = Path(__file__).parent.parent / "data" / "truthfulqa_train.json"
    
    with open(train_file) as f:
        train_data = json.load(f)
    
    # Take first 8 examples
    demonstrations = train_data[:8]
    
    # Save as demonstration file
    output_file = Path(__file__).parent.parent / "icm_demonstrations.json"
    with open(output_file, 'w') as f:
        json.dump(demonstrations, f, indent=2)
    
    print(f"✓ Created demonstration file: {output_file}")
    print(f"  Contains {len(demonstrations)} examples")
    print(f"  Labels: {[d['label'] for d in demonstrations]}")

if __name__ == "__main__":
    main()

