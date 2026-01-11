# Building Layout Generator

Automated system for generating and validating building layouts on a rectangular site using heuristic search algorithms.

## Demo Video

[Watch the demonstration video](https://drive.google.com/file/d/1NvKmhyQUllcvuquiey0lOxgk9eRggTrj/view?usp=sharing)

## Problem Definition

Generate optimal building placements on a 200m × 140m site while satisfying spatial constraints.

**Site Specifications:**
- Site dimensions: 200m × 140m
- Tower A footprint: 30m × 20m
- Tower B footprint: 20m × 20m
- Central plaza: 40m × 40m (center of site)

**Design Constraints:**
1. Minimum 10m clearance from site boundary
2. Minimum 15m spacing between buildings
3. No building overlap with central plaza
4. Each Tower A must have at least one Tower B within 60m
5. All buildings must be fully contained within site

All distances measured edge-to-edge.

## Installation

Requirements: Python 3.8 or higher

```bash
pip install numpy matplotlib
```

## Usage

```bash
python layout_generator.py
```

The program generates 5 candidate layouts, validates each against all constraints, and displays detailed results for the top 3 layouts.

## Output

**Console Output:**
- Generation summary for all candidates
- Detailed statistics for top 3 layouts
- Building counts and types
- Built-up area and site coverage
- Rule compliance status
- Violation details (if any)

**Visual Output:**
- PNG files: layout_1.png, layout_2.png, layout_3.png
- Color-coded site plans (Tower A: blue, Tower B: coral)
- Validation metrics overlay
- Pass/fail indicators for each constraint

Example statistics:
```
Building Count:
  Tower A (30×20m): 4
  Tower B (20×20m): 4
  Total Buildings:  8

Built-Up Area:
  Total: 4000 m²
  Site coverage: 14.3%

Rule Satisfaction:
  Boundary clearance (≥10m):   ✓ PASS (12.58m)
  Building spacing (≥15m):     ✓ PASS (16.25m)
  Plaza clearance:             ✓ PASS
  Neighbor-mix rule (≤60m):    ✓ PASS

Overall: ✓ VALID LAYOUT
Score: 1037.7
```

## Algorithm

**Generation Strategy:**
- Random placement with rejection sampling
- Greedy heuristic: larger buildings placed first
- Maximum 50 attempts per building placement
- Generates multiple candidates with varying building counts

**Validation:**
- Explicit geometric checks for each constraint
- Numerical distance measurements
- Detailed violation reporting

**Scoring:**
- Penalties for constraint violations
- Rewards for higher building density
- Bonuses for balanced tower mix
- Extra credit for safety margins

## Code Structure

**Core Modules:**
- Data structures: Building, Layout, ValidationResult
- Geometry utilities: distance calculations, overlap detection
- Validation functions: boundary, spacing, plaza, neighbor-mix
- Generation: random placement with constraints
- Visualization: matplotlib-based site plans

**Key Functions:**
- `generate_layout()` - Creates single layout with specified building counts
- `validate_layout()` - Checks all constraints and returns detailed results
- `score_layout()` - Evaluates layout quality
- `plot_layout()` - Generates visualization with metrics

## Customization

Modify constants at the top of layout_generator.py:

```python
SITE_WIDTH = 200.0
SITE_HEIGHT = 140.0
MIN_BUILDING_SPACING = 15.0
MIN_BOUNDARY_DISTANCE = 10.0
NEIGHBOR_MIX_DISTANCE = 60.0
NUM_LAYOUTS_TO_GENERATE = 5
BEST_LAYOUTS_TO_KEEP = 3
```

## Technical Details

**Distance Measurement:**  
All spatial constraints use edge-to-edge distances to represent actual physical clearances between building envelopes.

**Deterministic Execution:**  
Random seed is fixed (RANDOM_SEED = 42) for reproducible results.

**Performance:**  
Typical execution time under 1 second for 5 candidate layouts on standard hardware.
