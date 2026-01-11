"""
Building Layout Generator - Computational Design Assignment

Automatically generates, validates, scores, and visualizes building layouts
on a 200m × 140m rectangular site using heuristic search.

Usage:
    python layout_generator.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from dataclasses import dataclass
from typing import List, Tuple, Dict
import random


# ============================================================================
# CONSTANTS AND CONFIGURATION
# ============================================================================

# Site dimensions
SITE_WIDTH = 200.0  # meters
SITE_HEIGHT = 140.0  # meters

# Building footprints (width, height)
TOWER_A_SIZE = (30.0, 20.0)
TOWER_B_SIZE = (20.0, 20.0)

# Central plaza (centered on site)
PLAZA_SIZE = (40.0, 40.0)
PLAZA_X = (SITE_WIDTH - PLAZA_SIZE[0]) / 2  # 80.0
PLAZA_Y = (SITE_HEIGHT - PLAZA_SIZE[1]) / 2  # 50.0

# Rule parameters
MIN_BUILDING_SPACING = 15.0  # meters, edge-to-edge
MIN_BOUNDARY_DISTANCE = 10.0  # meters, edge-to-edge
NEIGHBOR_MIX_DISTANCE = 60.0  # meters, edge-to-edge

# Generation parameters
RANDOM_SEED = 42
MAX_PLACEMENT_ATTEMPTS = 1000
NUM_LAYOUTS_TO_GENERATE = 5
BEST_LAYOUTS_TO_KEEP = 3


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class Building:
    """Represents a building with position and type."""
    x: float  # Bottom-left corner x-coordinate
    y: float  # Bottom-left corner y-coordinate
    width: float
    height: float
    building_type: str  # 'A' or 'B'
    
    @property
    def center(self) -> Tuple[float, float]:
        """Returns the center point of the building."""
        return (self.x + self.width / 2, self.y + self.height / 2)
    
    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        """Returns (x_min, y_min, x_max, y_max)."""
        return (self.x, self.y, self.x + self.width, self.y + self.height)
    
    def __repr__(self):
        return f"Tower{self.building_type}({self.x:.1f},{self.y:.1f})"


@dataclass
class Layout:
    """Represents a complete site layout with multiple buildings."""
    buildings: List[Building]
    score: float = 0.0
    valid: bool = False
    
    def get_buildings_by_type(self, building_type: str) -> List[Building]:
        """Returns all buildings of specified type."""
        return [b for b in self.buildings if b.building_type == building_type]


@dataclass
class ValidationResult:
    """Contains detailed validation results for a layout."""
    valid: bool
    boundary_ok: bool
    spacing_ok: bool
    plaza_ok: bool
    neighbor_mix_ok: bool
    violations: List[str]
    min_building_spacing: float
    min_boundary_distance: float


# ============================================================================
# GEOMETRY UTILITIES
# ============================================================================

def rectangles_overlap(x1: float, y1: float, w1: float, h1: float,
                       x2: float, y2: float, w2: float, h2: float) -> bool:
    """
    Check if two axis-aligned rectangles overlap.
    
    Args:
        x1, y1, w1, h1: First rectangle (bottom-left corner and dimensions)
        x2, y2, w2, h2: Second rectangle (bottom-left corner and dimensions)
    
    Returns:
        True if rectangles overlap, False otherwise
    """
    return not (x1 + w1 <= x2 or  # rect1 is left of rect2
                x2 + w2 <= x1 or  # rect2 is left of rect1
                y1 + h1 <= y2 or  # rect1 is below rect2
                y2 + h2 <= y1)    # rect2 is below rect1


def edge_to_edge_distance(b1: Building, b2: Building) -> float:
    """
    Calculate the minimum edge-to-edge distance between two buildings.
    
    Args:
        b1, b2: Two Building objects
    
    Returns:
        Minimum distance between edges (can be negative if overlapping)
    """
    x1_min, y1_min, x1_max, y1_max = b1.bounds
    x2_min, y2_min, x2_max, y2_max = b2.bounds
    
    # Horizontal and vertical distances
    dx = max(0, max(x1_min - x2_max, x2_min - x1_max))
    dy = max(0, max(y1_min - y2_max, y2_min - y1_max))
    
    # If both are zero, buildings overlap or touch
    if dx == 0 and dy == 0:
        # Calculate penetration depth (negative distance)
        x_overlap = min(x1_max, x2_max) - max(x1_min, x2_min)
        y_overlap = min(y1_max, y2_max) - max(y1_min, y2_min)
        return -min(x_overlap, y_overlap)
    
    # If one is zero, distance is the other
    if dx == 0:
        return dy
    if dy == 0:
        return dx
    
    # Both positive: buildings separated in both axes, use Euclidean distance
    return np.sqrt(dx**2 + dy**2)


def distance_to_boundary(building: Building) -> float:
    """
    Calculate minimum distance from building edges to site boundary.
    
    Args:
        building: Building object
    
    Returns:
        Minimum distance to boundary (negative if outside site)
    """
    x_min, y_min, x_max, y_max = building.bounds
    
    # Distance to each boundary
    dist_left = x_min
    dist_right = SITE_WIDTH - x_max
    dist_bottom = y_min
    dist_top = SITE_HEIGHT - y_max
    
    return min(dist_left, dist_right, dist_bottom, dist_top)


def building_overlaps_plaza(building: Building) -> bool:
    """
    Check if a building overlaps with the central plaza.
    
    Args:
        building: Building object
    
    Returns:
        True if building overlaps plaza, False otherwise
    """
    return rectangles_overlap(
        building.x, building.y, building.width, building.height,
        PLAZA_X, PLAZA_Y, PLAZA_SIZE[0], PLAZA_SIZE[1]
    )


# ============================================================================
# VALIDATION FUNCTIONS
# ============================================================================

def check_boundary_clearance(layout: Layout) -> Tuple[bool, float, List[str]]:
    """
    Check if all buildings maintain minimum distance from site boundary.
    
    Args:
        layout: Layout to validate
    
    Returns:
        (all_ok, min_distance, violations)
    """
    violations = []
    min_dist = float('inf')
    
    for i, building in enumerate(layout.buildings):
        dist = distance_to_boundary(building)
        min_dist = min(min_dist, dist)
        
        if dist < MIN_BOUNDARY_DISTANCE:
            violations.append(
                f"Building {i} (Tower{building.building_type}) at "
                f"({building.x:.1f},{building.y:.1f}) has only {dist:.2f}m "
                f"clearance to boundary (requires {MIN_BOUNDARY_DISTANCE}m)"
            )
    
    return len(violations) == 0, min_dist, violations


def check_building_spacing(layout: Layout) -> Tuple[bool, float, List[str]]:
    """
    Check if all buildings maintain minimum spacing from each other.
    
    Args:
        layout: Layout to validate
    
    Returns:
        (all_ok, min_distance, violations)
    """
    violations = []
    min_dist = float('inf')
    
    buildings = layout.buildings
    for i in range(len(buildings)):
        for j in range(i + 1, len(buildings)):
            dist = edge_to_edge_distance(buildings[i], buildings[j])
            min_dist = min(min_dist, dist)
            
            if dist < MIN_BUILDING_SPACING:
                violations.append(
                    f"Buildings {i} and {j} (Tower{buildings[i].building_type} "
                    f"and Tower{buildings[j].building_type}) have only {dist:.2f}m "
                    f"spacing (requires {MIN_BUILDING_SPACING}m)"
                )
    
    return len(violations) == 0, min_dist, violations


def check_plaza_clearance(layout: Layout) -> Tuple[bool, List[str]]:
    """
    Check if all buildings avoid overlapping the central plaza.
    
    Args:
        layout: Layout to validate
    
    Returns:
        (all_ok, violations)
    """
    violations = []
    
    for i, building in enumerate(layout.buildings):
        if building_overlaps_plaza(building):
            violations.append(
                f"Building {i} (Tower{building.building_type}) at "
                f"({building.x:.1f},{building.y:.1f}) overlaps the central plaza"
            )
    
    return len(violations) == 0, violations


def check_neighbor_mix_rule(layout: Layout) -> Tuple[bool, List[str]]:
    """
    Check neighbor-mix rule: every Tower A must have at least one Tower B within 60m.
    
    Distance measured edge-to-edge for consistency with other rules.
    
    Args:
        layout: Layout to validate
    
    Returns:
        (all_ok, violations)
    """
    violations = []
    
    tower_a_buildings = layout.get_buildings_by_type('A')
    tower_b_buildings = layout.get_buildings_by_type('B')
    
    for i, tower_a in enumerate(tower_a_buildings):
        # Find closest Tower B
        min_dist_to_b = float('inf')
        for tower_b in tower_b_buildings:
            dist = edge_to_edge_distance(tower_a, tower_b)
            min_dist_to_b = min(min_dist_to_b, dist)
        
        if min_dist_to_b > NEIGHBOR_MIX_DISTANCE:
            violations.append(
                f"TowerA at ({tower_a.x:.1f},{tower_a.y:.1f}) has no TowerB "
                f"within {NEIGHBOR_MIX_DISTANCE}m (closest: {min_dist_to_b:.2f}m)"
            )
    
    return len(violations) == 0, violations


def validate_layout(layout: Layout) -> ValidationResult:
    """
    Comprehensive validation of a layout against all rules.
    
    Args:
        layout: Layout to validate
    
    Returns:
        ValidationResult with detailed diagnostics
    """
    all_violations = []
    
    # Check each rule
    boundary_ok, min_boundary_dist, boundary_violations = check_boundary_clearance(layout)
    all_violations.extend(boundary_violations)
    
    spacing_ok, min_spacing_dist, spacing_violations = check_building_spacing(layout)
    all_violations.extend(spacing_violations)
    
    plaza_ok, plaza_violations = check_plaza_clearance(layout)
    all_violations.extend(plaza_violations)
    
    neighbor_mix_ok, neighbor_violations = check_neighbor_mix_rule(layout)
    all_violations.extend(neighbor_violations)
    
    # Overall validity
    valid = boundary_ok and spacing_ok and plaza_ok and neighbor_mix_ok
    
    return ValidationResult(
        valid=valid,
        boundary_ok=boundary_ok,
        spacing_ok=spacing_ok,
        plaza_ok=plaza_ok,
        neighbor_mix_ok=neighbor_mix_ok,
        violations=all_violations,
        min_building_spacing=min_spacing_dist,
        min_boundary_distance=min_boundary_dist
    )


# ============================================================================
# SCORING FUNCTION
# ============================================================================

def score_layout(layout: Layout, validation: ValidationResult) -> float:
    """
    Score a layout based on multiple criteria.
    
    Higher score is better. Considers:
    - Validity (invalid layouts get penalty)
    - Number of buildings (more is better, if valid)
    - Built-up area coverage
    - Balanced mix of Tower A and B
    - Clearance margins (more clearance is better)
    
    Args:
        layout: Layout to score
        validation: Validation results
    
    Returns:
        Score value (higher is better)
    """
    score = 0.0
    
    # Base score: number of buildings
    num_buildings = len(layout.buildings)
    score += num_buildings * 10
    
    # Invalid layouts get severe penalty
    if not validation.valid:
        score -= 1000
        # But give partial credit for how close to valid
        if not validation.boundary_ok:
            score -= 100
        if not validation.spacing_ok:
            score -= 100
        if not validation.plaza_ok:
            score -= 100
        if not validation.neighbor_mix_ok:
            score -= 50 * len([v for v in validation.violations if 'TowerA' in v])
        return score
    
    # Bonus for valid layouts
    score += 500
    
    # Reward built-up area
    total_area = sum(b.width * b.height for b in layout.buildings)
    score += total_area * 0.1
    
    # Reward balanced mix (prefer some diversity)
    num_a = len(layout.get_buildings_by_type('A'))
    num_b = len(layout.get_buildings_by_type('B'))
    if num_a > 0 and num_b > 0:
        ratio = min(num_a, num_b) / max(num_a, num_b)
        score += ratio * 50  # Bonus for balanced mix
    
    # Reward better clearances (safety margin)
    if validation.min_boundary_distance > MIN_BOUNDARY_DISTANCE:
        score += (validation.min_boundary_distance - MIN_BOUNDARY_DISTANCE) * 2
    if validation.min_building_spacing > MIN_BUILDING_SPACING:
        score += (validation.min_building_spacing - MIN_BUILDING_SPACING) * 2
    
    return score


# ============================================================================
# LAYOUT GENERATION
# ============================================================================

def try_place_building(layout: Layout, building_type: str, 
                       max_attempts: int = 50) -> bool:
    """
    Attempt to place a building of given type in a valid location.
    
    Uses random placement with rejection sampling. Checks for:
    - Site boundaries
    - Building spacing
    - Plaza overlap
    
    Args:
        layout: Current layout to add building to
        building_type: 'A' or 'B'
        max_attempts: Maximum placement attempts
    
    Returns:
        True if building was successfully placed, False otherwise
    """
    width, height = TOWER_A_SIZE if building_type == 'A' else TOWER_B_SIZE
    
    for _ in range(max_attempts):
        # Random position with boundary clearance
        x = random.uniform(MIN_BOUNDARY_DISTANCE, 
                          SITE_WIDTH - width - MIN_BOUNDARY_DISTANCE)
        y = random.uniform(MIN_BOUNDARY_DISTANCE, 
                          SITE_HEIGHT - height - MIN_BOUNDARY_DISTANCE)
        
        new_building = Building(x, y, width, height, building_type)
        
        # Check if position is valid
        valid = True
        
        # Check plaza overlap
        if building_overlaps_plaza(new_building):
            continue
        
        # Check spacing from existing buildings
        for existing in layout.buildings:
            dist = edge_to_edge_distance(new_building, existing)
            if dist < MIN_BUILDING_SPACING:
                valid = False
                break
        
        if valid:
            layout.buildings.append(new_building)
            return True
    
    return False


def generate_layout(num_tower_a: int, num_tower_b: int) -> Layout:
    """
    Generate a single layout with specified number of each tower type.
    
    Uses greedy random placement with rejection sampling.
    
    Args:
        num_tower_a: Number of Tower A to place
        num_tower_b: Number of Tower B to place
    
    Returns:
        Generated Layout (may be invalid if placement fails)
    """
    layout = Layout(buildings=[])
    
    # Place Tower A buildings first (larger)
    for _ in range(num_tower_a):
        if not try_place_building(layout, 'A'):
            break  # Could not place, return partial layout
    
    # Place Tower B buildings
    for _ in range(num_tower_b):
        if not try_place_building(layout, 'B'):
            break
    
    return layout


def generate_multiple_layouts(num_layouts: int) -> List[Layout]:
    """
    Generate multiple layouts with varying configurations.
    
    Uses heuristic search: generates many candidates with different
    building counts, validates and scores each, keeps the best.
    
    Args:
        num_layouts: Number of layouts to generate
    
    Returns:
        List of generated layouts
    """
    layouts = []
    
    print(f"Generating {num_layouts} candidate layouts...")
    
    for i in range(num_layouts):
        # Vary the number of each building type
        # More Tower B than Tower A to satisfy neighbor-mix rule
        num_a = random.randint(3, 8)
        num_b = random.randint(num_a, 15)  # Ensure enough B for A
        
        layout = generate_layout(num_a, num_b)
        
        # Validate and score
        validation = validate_layout(layout)
        layout.valid = validation.valid
        layout.score = score_layout(layout, validation)
        
        layouts.append(layout)
        
        status = "✓ VALID" if layout.valid else "✗ INVALID"
        print(f"  Layout {i+1}: {len(layout.buildings)} buildings "
              f"(A:{len(layout.get_buildings_by_type('A'))}, "
              f"B:{len(layout.get_buildings_by_type('B'))}) - "
              f"{status}, Score: {layout.score:.1f}")
    
    return layouts


# ============================================================================
# STATISTICS
# ============================================================================

def print_layout_statistics(layout: Layout, validation: ValidationResult, 
                           layout_number: int):
    """
    Print comprehensive statistics for a layout.
    
    Args:
        layout: Layout to analyze
        validation: Validation results
        layout_number: Layout index for display
    """
    print(f"\n{'='*70}")
    print(f"LAYOUT {layout_number} STATISTICS")
    print(f"{'='*70}")
    
    # Building counts
    num_a = len(layout.get_buildings_by_type('A'))
    num_b = len(layout.get_buildings_by_type('B'))
    print(f"Building Count:")
    print(f"  Tower A (30×20m): {num_a}")
    print(f"  Tower B (20×20m): {num_b}")
    print(f"  Total Buildings:  {len(layout.buildings)}")
    
    # Areas
    area_a = num_a * TOWER_A_SIZE[0] * TOWER_A_SIZE[1]
    area_b = num_b * TOWER_B_SIZE[0] * TOWER_B_SIZE[1]
    total_built_area = area_a + area_b
    site_area = SITE_WIDTH * SITE_HEIGHT
    coverage = (total_built_area / site_area) * 100
    
    print(f"\nBuilt-Up Area:")
    print(f"  Tower A total: {area_a:.0f} m²")
    print(f"  Tower B total: {area_b:.0f} m²")
    print(f"  Total:         {total_built_area:.0f} m²")
    print(f"  Site coverage: {coverage:.1f}%")
    
    # Rule validation
    print(f"\nRule Satisfaction:")
    print(f"  Boundary clearance (≥10m):     {' ✓ PASS' if validation.boundary_ok else ' ✗ FAIL'}")
    print(f"    Min distance: {validation.min_boundary_distance:.2f}m")
    print(f"  Building spacing (≥15m):       {' ✓ PASS' if validation.spacing_ok else ' ✗ FAIL'}")
    print(f"    Min distance: {validation.min_building_spacing:.2f}m")
    print(f"  Plaza clearance:               {' ✓ PASS' if validation.plaza_ok else ' ✗ FAIL'}")
    print(f"  Neighbor-mix rule (≤60m):      {' ✓ PASS' if validation.neighbor_mix_ok else ' ✗ FAIL'}")
    
    # Overall
    print(f"\nOverall: {'✓ VALID LAYOUT' if validation.valid else '✗ INVALID LAYOUT'}")
    print(f"Score: {layout.score:.1f}")
    
    # Violations
    if validation.violations:
        print(f"\nViolations ({len(validation.violations)}):")
        for violation in validation.violations:
            print(f"  • {violation}")


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_layout(layout: Layout, validation: ValidationResult, 
                layout_number: int, filename: str = None):
    """
    Visualize a layout using matplotlib.
    
    Args:
        layout: Layout to visualize
        validation: Validation results
        layout_number: Layout index for title
        filename: Optional filename to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 9))
    
    # Site boundary
    site_rect = patches.Rectangle(
        (0, 0), SITE_WIDTH, SITE_HEIGHT,
        linewidth=3, edgecolor='black', facecolor='lightgray', alpha=0.3
    )
    ax.add_patch(site_rect)
    
    # Central plaza
    plaza_rect = patches.Rectangle(
        (PLAZA_X, PLAZA_Y), PLAZA_SIZE[0], PLAZA_SIZE[1],
        linewidth=2, edgecolor='darkgreen', facecolor='lightgreen', 
        alpha=0.6, label='Central Plaza (40×40m)'
    )
    ax.add_patch(plaza_rect)
    
    # Buildings
    for i, building in enumerate(layout.buildings):
        if building.building_type == 'A':
            color = 'royalblue'
            label = 'Tower A (30×20m)' if i == 0 else None
        else:
            color = 'coral'
            label = 'Tower B (20×20m)' if building.building_type == 'B' and \
                   all(b.building_type != 'B' or j >= i for j, b in enumerate(layout.buildings[:i])) else None
        
        building_rect = patches.Rectangle(
            (building.x, building.y), building.width, building.height,
            linewidth=1.5, edgecolor='black', facecolor=color, 
            alpha=0.8, label=label
        )
        ax.add_patch(building_rect)
        
        # Building label
        cx, cy = building.center
        ax.text(cx, cy, building.building_type, 
               ha='center', va='center', fontsize=10, fontweight='bold', 
               color='white')
    
    # Title and labels
    status = "VALID ✓" if validation.valid else "INVALID ✗"
    num_a = len(layout.get_buildings_by_type('A'))
    num_b = len(layout.get_buildings_by_type('B'))
    
    ax.set_title(
        f'Layout {layout_number} - {status}\n'
        f'{len(layout.buildings)} Buildings (Tower A: {num_a}, Tower B: {num_b}) | '
        f'Score: {layout.score:.1f}',
        fontsize=14, fontweight='bold', pad=15
    )
    
    ax.set_xlabel('X (meters)', fontsize=11)
    ax.set_ylabel('Y (meters)', fontsize=11)
    ax.set_xlim(-5, SITE_WIDTH + 5)
    ax.set_ylim(-5, SITE_HEIGHT + 5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper right', fontsize=9)
    
    # Add text box with key metrics
    metrics_text = (
        f"Boundary clearance: {validation.min_boundary_distance:.1f}m (req: ≥10m)\n"
        f"Building spacing: {validation.min_building_spacing:.1f}m (req: ≥15m)\n"
        f"Rules: "
        f"{'✓' if validation.boundary_ok else '✗'}Boundary "
        f"{'✓' if validation.spacing_ok else '✗'}Spacing "
        f"{'✓' if validation.plaza_ok else '✗'}Plaza "
        f"{'✓' if validation.neighbor_mix_ok else '✗'}Mix"
    )
    
    ax.text(
        0.02, 0.02, metrics_text,
        transform=ax.transAxes,
        fontsize=8,
        verticalalignment='bottom',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    )
    
    plt.tight_layout()
    
    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"  Saved figure: {filename}")
    
    plt.show()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    print("="*70)
    print("BUILDING LAYOUT GENERATOR")
    print("Computational Design Assignment - Urban Layout Optimization")
    print("="*70)
    print(f"\nSite: {SITE_WIDTH}m × {SITE_HEIGHT}m")
    print(f"Tower A: {TOWER_A_SIZE[0]}m × {TOWER_A_SIZE[1]}m")
    print(f"Tower B: {TOWER_B_SIZE[0]}m × {TOWER_B_SIZE[1]}m")
    print(f"Central Plaza: {PLAZA_SIZE[0]}m × {PLAZA_SIZE[1]}m at center")
    print(f"\nRules:")
    print(f"  • Min boundary clearance: {MIN_BOUNDARY_DISTANCE}m")
    print(f"  • Min building spacing: {MIN_BUILDING_SPACING}m")
    print(f"  • Plaza: no building overlap")
    print(f"  • Neighbor-mix: every Tower A needs Tower B within {NEIGHBOR_MIX_DISTANCE}m")
    print()
    
    # Set random seed for reproducibility
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    # Generate multiple candidate layouts
    layouts = generate_multiple_layouts(NUM_LAYOUTS_TO_GENERATE)
    
    # Sort by score and keep best
    layouts.sort(key=lambda l: l.score, reverse=True)
    best_layouts = layouts[:BEST_LAYOUTS_TO_KEEP]
    
    print(f"\n{'='*70}")
    print(f"KEEPING TOP {BEST_LAYOUTS_TO_KEEP} LAYOUTS")
    print(f"{'='*70}")
    
    # Analyze and visualize best layouts
    for i, layout in enumerate(best_layouts, 1):
        validation = validate_layout(layout)
        
        # Print statistics
        print_layout_statistics(layout, validation, i)
        
        # Visualize
        filename = f"layout_{i}.png"
        plot_layout(layout, validation, i, filename)
    
    print(f"\n{'='*70}")
    print("GENERATION COMPLETE")
    print(f"{'='*70}")
    print(f"\nGenerated {NUM_LAYOUTS_TO_GENERATE} candidate layouts")
    print(f"Displayed top {BEST_LAYOUTS_TO_KEEP} layouts")
    
    num_valid = sum(1 for l in best_layouts if l.valid)
    print(f"Valid layouts: {num_valid}/{BEST_LAYOUTS_TO_KEEP}")
    
    if num_valid > 0:
        print(f"\n✓ SUCCESS: Generated valid building layouts!")
    else:
        print(f"\n⚠ WARNING: No fully valid layouts generated.")
        print(f"  Consider relaxing constraints or increasing generation attempts.")


if __name__ == "__main__":
    main()



