#!/bin/bash
# Script to rename all synthetic -> simulated references
# Run from project root directory

echo "==============================================================="
echo "Terminology Migration: Synthetic → Simulated"
echo "==============================================================="
echo ""
echo "This script will update all references from 'synthetic' to"
echo "'simulated' throughout the codebase."
echo ""
read -p "Press Enter to continue or Ctrl+C to cancel..."
echo ""

# Create backup directory
BACKUP_DIR=".terminology_backup_$(date +%Y%m%d_%H%M%S)"
echo "Creating backup in $BACKUP_DIR..."
mkdir -p "$BACKUP_DIR"
cp -r . "$BACKUP_DIR/"
echo "✓ Backup created"
echo ""

# Counter for changes
total_files=0

# Function to update files
update_files() {
    local pattern=$1
    local file_type=$2
    
    echo "Updating $file_type files..."
    
    find . -type f -name "$pattern" \
        ! -path "./$BACKUP_DIR/*" \
        ! -path "./.git/*" \
        ! -path "./venv/*" \
        ! -path "./.venv/*" \
        ! -path "./node_modules/*" | while read file; do
        
        # Skip binary files
        if file "$file" | grep -q text; then
            # Create temp file
            temp_file="${file}.tmp"
            
            # Apply replacements
            sed \
                -e 's/EnhancedSynthSpec/EnhancedSimSpec/g' \
                -e 's/EnhancedSynthGenerator/EnhancedSimGenerator/g' \
                -e 's/SynthSpec/SimSpec/g' \
                -e 's/SynthGenerator/SimGenerator/g' \
                -e 's/make_synth/make_sim/g' \
                -e 's/make-synth/make-sim/g' \
                -e 's/synth_spec/sim_spec/g' \
                -e 's/synth_data/sim_data/g' \
                -e 's/synth_/sim_/g' \
                -e 's/synthetic dataset/simulated dataset/g' \
                -e 's/Synthetic dataset/Simulated dataset/g' \
                -e 's/Synthetic Data/Simulated Data/g' \
                -e 's/synthetic data/simulated data/g' \
                -e 's/Synthetic/Simulated/g' \
                -e 's/synthetic/simulated/g' \
                "$file" > "$temp_file"
            
            # Check if file was actually modified
            if ! cmp -s "$file" "$temp_file"; then
                mv "$temp_file" "$file"
                echo "  ✓ Updated: $file"
                ((total_files++))
            else
                rm "$temp_file"
            fi
        fi
    done
}

# Update Python files
update_files "*.py" "Python"

# Update Markdown files
update_files "*.md" "Markdown"

# Update YAML files
update_files "*.yaml" "YAML"
update_files "*.yml" "YAML"

# Update TOML files
update_files "*.toml" "TOML"

# Update text files
update_files "*.txt" "Text"

# Update JSON files (be careful with these)
update_files "*.json" "JSON"

echo ""
echo "==============================================================="
echo "Migration Summary"
echo "==============================================================="
echo "Total files updated: $total_files"
echo "Backup location: $BACKUP_DIR"
echo ""
echo "Next steps:"
echo "  1. Review changes: git diff"
echo "  2. Run tests: pytest"
echo "  3. Check imports: python -c 'from clustering.examples.enhanced_data import EnhancedSimSpec'"
echo "  4. If satisfied, commit: git add -A && git commit -m 'Rename: synthetic → simulated'"
echo "  5. Remove backup: rm -rf $BACKUP_DIR"
echo ""
echo "If you need to revert:"
echo "  cp -r $BACKUP_DIR/* ."
echo ""
echo "✓ Migration complete!"

