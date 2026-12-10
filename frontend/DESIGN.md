---
name: Clinical Precision AI
colors:
  surface: '#f8f9ff'
  surface-dim: '#cbdbf5'
  surface-bright: '#f8f9ff'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#eff4ff'
  surface-container: '#e5eeff'
  surface-container-high: '#dce9ff'
  surface-container-highest: '#d3e4fe'
  on-surface: '#0b1c30'
  on-surface-variant: '#434655'
  inverse-surface: '#213145'
  inverse-on-surface: '#eaf1ff'
  outline: '#737686'
  outline-variant: '#c3c6d7'
  surface-tint: '#0053db'
  primary: '#004ac6'
  on-primary: '#ffffff'
  primary-container: '#2563eb'
  on-primary-container: '#eeefff'
  inverse-primary: '#b4c5ff'
  secondary: '#565e74'
  on-secondary: '#ffffff'
  secondary-container: '#dae2fd'
  on-secondary-container: '#5c647a'
  tertiary: '#4e565d'
  on-tertiary: '#ffffff'
  tertiary-container: '#676e76'
  on-tertiary-container: '#eaf1fa'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#dbe1ff'
  primary-fixed-dim: '#b4c5ff'
  on-primary-fixed: '#00174b'
  on-primary-fixed-variant: '#003ea8'
  secondary-fixed: '#dae2fd'
  secondary-fixed-dim: '#bec6e0'
  on-secondary-fixed: '#131b2e'
  on-secondary-fixed-variant: '#3f465c'
  tertiary-fixed: '#dce3ec'
  tertiary-fixed-dim: '#c0c7d0'
  on-tertiary-fixed: '#151c23'
  on-tertiary-fixed-variant: '#40484f'
  background: '#f8f9ff'
  on-background: '#0b1c30'
  surface-variant: '#d3e4fe'
typography:
  headline-xl:
    fontFamily: Inter
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 40px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.015em
  headline-md:
    fontFamily: Inter
    fontSize: 20px
    fontWeight: '500'
    lineHeight: 28px
    letterSpacing: -0.01em
  headline-sm:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '600'
    lineHeight: 24px
    letterSpacing: -0.005em
  body-lg:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
    letterSpacing: 0em
  body-md:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
    letterSpacing: 0em
  body-sm:
    fontFamily: Inter
    fontSize: 13px
    fontWeight: '400'
    lineHeight: 18px
    letterSpacing: 0em
  label-lg:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '500'
    lineHeight: 20px
    letterSpacing: 0.01em
  label-md:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0.02em
  label-sm:
    fontFamily: Inter
    fontSize: 11px
    fontWeight: '600'
    lineHeight: 14px
    letterSpacing: 0.04em
  code-sm:
    fontFamily: JetBrains Mono
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 16px
    letterSpacing: 0em
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  gutter: 1rem
  gutter-lg: 1.5rem
  margin: 1.5rem
  margin-lg: 2rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 1rem
  space-lg: 1.5rem
  space-xl: 2.5rem
---

## Brand & Style

This design system embodies pure clinical precision, diagnostic restraint, and uncompromising clarity tailored for academic defense and real-world clinical evaluation. The interface addresses oncology specialists, radiologists, and clinical researchers who require immediate, unambiguous data comprehension without decorative friction. 

The aesthetic style is **Clinical Minimalism**: an elevated, high-clarity framework anchored in absolute functional rigor. Visual weight is communicated strictly through typographic cadence, disciplined structural whitespace, and hairline borders rather than ambient decoration or heavy shadows. Every element projects the intellectual weight and dependability expected of high-stakes diagnostic decision support systems:
- **Tone:** Methodical, empirical, serene, authoritative.
- **Visual Hygiene:** Zero decorative gradients, no ornamental skeuomorphism or drop shadows, no non-functional charts. Visual clutter is treated as a clinical liability.
- **Diagnostic Focus:** High contrast between critical imaging zones and structural UI, preserving radiologic accuracy across varying ambient light conditions in reading rooms.

## Colors

The palette is strictly calibrated for maximum visual clarity, surgical focus, and clinical contrast:

- **Canvases & Surfaces:** 
  - Pure Base (`#FFFFFF`): Main diagnostic viewport, detail panes, and primary interactive card surfaces.
  - Subsurface / Neutral 50 (`#F8FAFC`): Structural page backdrops, inactive panels, and surrounding application frame.
  - Subsurface Elevated / Neutral 100 (`#F1F5F9`): Toolbars, data table headers, and segregated auxiliary readouts.
- **Typography & Structure:**
  - Deep Navy Primary (`#0F172A`): High-priority clinical findings, primary diagnostic titles, active values, and primary buttons.
  - Deep Navy Secondary (`#1E293B`): Body text, form field labels, and secondary interactive actions.
  - Slate Muted (`#475569`): Diagnostic metadata, units of measurement, patient history descriptors.
  - Slate Subtle (`#64748B`): Column headers, placeholder values, and timestamp indicators.
- **Clinical Blue Accents:**
  - Precision Blue (`#2563EB`): Dedicated strictly to verified AI inference indicators, primary actionable selections, and active diagnostic navigation.
  - Deep Accent (`#1D4ED8`): Hover and interaction confirmation state for primary clinical triggers.
  - Focused Highlight (`#3B82F6`): Focus rings, bounding box crosshairs, and segment selection markers.
  - Soft Clinical Wash (`#EFF6FF`): AI confidence backgrounds, active row highlights, and patient case status tags.
- **Hairline Structural Boundaries:**
  - Primary Dividing Lines (`#E2E8F0`): Strict 1px separators defining grid architecture and split view panes.
  - Boundary Highlights (`#CBD5E1`): Active panel boundaries, unselected form borders, and slider track grounds.

## Typography

The typographic engine relies on **Inter** to deliver unyielding optical legibility, strict vertical alignment, and uniform horizontal rhythm across high-density numerical tables and diagnostic summaries.

- **Numerals & Metrics:** Tabular lining figures (`tnum`) must be enforced across all clinical metrics, BI-RADS assessment classifications, confidence intervals, and spatial coordinates to prevent optical drift during diagnostic scans.
- **Hierarchy & Restraint:** Typographic scale is kept conservative; titles do not exceed 32px to safeguard screen real estate for imaging panels and histological slice viewers.
- **Telemetry & Technical Meta:** Specialized diagnostic inputs, accession codes, DICOM header tags, and model latency timings utilize a dedicated monospace alternative (`JetBrains Mono`) set in `code-sm` to differentiate raw telemetry from verified clinical reports.

## Layout & Spacing

The structural layout uses an asymmetrical, high-utility diagnostic workbench framework:

- **Workbench Architecture:** Built upon a 12-column responsive fluid grid with 1rem (16px) gutters on mobile and tablet, expanding to 1.5rem (24px) gutters on medical displays (>= 1280px).
- **Three-Tier Workspace Split:**
  1. *Patient & Case Registry (Left Rail, 280px fixed width):* Fast vertical scrolling of intake cohorts, accession tags, and pre-screening status.
  2. *Primary Diagnostic Viewport (Central Fluid Region, min-width 640px):* Dedicated to full-resolution DICOM viewing, heatmaps, and multi-slice mammographic scans.
  3. *Inference & Pathology Summary (Right Rail, 380px fixed width):* Dedicated to AI confidence scoring, lesion segmentation coordinates, BI-RADS scoring inputs, and sign-off actions.
- **Rhythm & White Space:** Generous internal paddings (`space-lg`) counterbalance information-dense tables, creating a deliberate visual sanctuary around critical diagnostic calls to minimize cognitive fatigue.

## Elevation & Depth

This system intentionally rejects ambient elevation shadows, diffuse drop shadows, and simulated depth. Diagnostic authenticity demands that interface elements lie on an honest, clinical planar system:

- **Hairline Demarcation:** Depth and separation are achieved exclusively using single-pixel, hairline outlines (`1px solid #E2E8F0` on canvas, `#CBD5E1` on interactive surfaces).
- **Surface Nesting:** Visual hierarchy is communicated through subtle tonal step-downs: `#FFFFFF` sits directly on `#F8FAFC`, with supplementary utility drawers and sub-headers anchored in `#F1F5F9`.
- **Modals & Overlays:** Where an imperative interrupt is legally required (e.g., permanent report sign-off), the panel uses pure `#FFFFFF` bounded by a strict `1px solid #CBD5E1` border and surrounded by a restrained, non-tinted `#0F172A` backdrop mask at 20% opacity without blur filters.

## Shapes

The design uses refined micro-radii to balance surgical exactness with contemporary elegance:

- **Corner Radii Tokens:**
  - Base Micro Elements (`0.25rem` / `rounded`): Input controls, table selection row indicators, tool buttons, and small tags.
  - Structural Panels (`0.5rem` / `rounded-lg`): Floating tool palettes, secondary data cards, and viewport tool headers.
  - Core Viewports (`0.75rem` / `rounded-xl`): The primary DICOM viewing container, top-level dashboard wrappers, and clinical review modules.
- **Edge Definition:** All rounded surfaces retain their razor-sharp 1px hairline stroke. No soft feathered corners or pill shapes are permitted, ensuring the software maintains a serious, scientific demeanor.

## Components

### Buttons
- **Primary Clinical Action:** Background `#0F172A`, text `#FFFFFF`, 1px border `#0F172A`. Hover: `#1E293B`. Dedicated to irrevocable actions such as "Submit Diagnostic Evaluation" or "Export Pathology Report".
- **AI Assist Action:** Background `#2563EB`, text `#FFFFFF`, border `#2563EB`. Hover: `#1D4ED8`. Dedicated to model inference actions (e.g., "Run Segmentation", "Recalculate Risk").
- **Secondary / Neutral:** Background `#FFFFFF`, text `#0F172A`, 1px hairline border `#E2E8F0`. Hover: background `#F8FAFC`, border `#CBD5E1`.
- **Tertiary / Utility:** Background transparent, text `#475569`, border transparent. Hover: background `#F1F5F9`, text `#0F172A`.

### Diagnostic Chips & Tags
- Height: 24px fixed. Font: `label-sm` (uppercase, track 0.04em).
- **BI-RADS Classification:** Background `#EFF6FF`, text `#1D4ED8`, border `1px solid #BFDBFE`.
- **Verified Benign:** Background `#F8FAFC`, text `#334155`, border `1px solid #E2E8F0`.
- **Suspected Malignant:** Background `#FEF2F2`, text `#B91C1C`, border `1px solid #FECACA`.

### Form Inputs & Selectors
- Background: `#FFFFFF`. Border: `1px solid #CBD5E1`. Padding: 8px 12px. Radius: `0.25rem`.
- Focus state: Border color `#2563EB` with an exact `0 0 0 1px #2563EB` ring. No multi-stop glows.
- Labeling: `label-md` in `#1E293B` positioned strictly above the field with 4px gap.

### Checkboxes & Radios
- Size: 16px × 16px. Border: `1px solid #CBD5E1`. Radius: `2px` for checkboxes, circular for radios.
- Selected: Background `#2563EB` with crisp white inner glyph.

### Clinical Data Tables
- Header: `#F8FAFC`, text in `label-sm` (`#64748B`), bottom border `1px solid #E2E8F0`.
- Rows: `#FFFFFF`, alternating hover state to `#F8FAFC`. Dividing line: `1px solid #F1F5F9`.
- Metrics: Right-aligned with tabular lining numerals.

### Image Viewport Panels
- Canvas: Deep solid `#000000` or `#0F172A` purely contained within a `rounded-xl` boundary (`1px solid #E2E8F0`).
- Floating Overlay Bar: Translucent solid `#FFFFFF` (non-blurred), border `1px solid #E2E8F0`, padding 4px 8px, containing monochrome line icons (1.5px stroke).