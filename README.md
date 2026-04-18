# YOLOv11-Ghost-CBAM

A lightweight, attention-enhanced variant of [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics) (v8.4.7) incorporating **Ghost convolutions** for computational efficiency and **CBAM attention** for improved feature discrimination.

---

## Motivation

Standard YOLOv11 uses regular convolutions throughout the backbone, neck, and detection head. This modified version targets two goals:

1. **Reduce FLOPs and parameter count** for edge/embedded deployment by replacing Conv blocks with Ghost-based equivalents.
2. **Improve detection quality** on small or occluded objects by adding channel and spatial attention via CBAM.

---

## Changes from Base YOLOv11

### Modified Files

| File | Nature of Change |
|------|-----------------|
| `ultralytics/nn/modules/block.py` | Added 4 new module classes (~148 lines) |
| `ultralytics/nn/modules/head.py` | Detection head Conv layers replaced with GhostModule |
| `ultralytics/nn/tasks.py` | Module registration, width-scaling, and arg-parsing for new modules |
| `ultralytics/nn/modules/__init__.py` | Exports updated to include new modules |

### Added Files

| File | Purpose |
|------|---------|
| `ultralytics/nn/modules/CustomCBAM.py` | Standalone CBAM attention module |
| `ultralytics/nn/modules/CustomGhostBottleneck.py` | Standalone Ghost bottleneck module |
| `ultralytics/nn/modules/custom_modules.py` | Base custom module placeholder |

---

## New Modules

### GhostModule

Efficient drop-in replacement for standard `Conv`. Generates `c2` output channels via two parallel paths:

- **Primary path** — standard convolution produces `c2 // 2` channels
- **Cheap path** — depthwise convolution on primary output produces the remaining `c2 // 2` channels

The two outputs are concatenated to form the full `c2`-channel feature map.

```
Input (c1) → PrimaryConv → c2//2 features ──────────────────────┐
                               └→ DepthwiseConv → c2//2 features ─┤ cat → c2
```

**Benefit:** ~40–50% fewer FLOPs vs standard convolution with comparable feature capacity.

---

### CustomGhostBottleneck

A residual bottleneck block built from two stacked GhostModules:

```
Input (c1) → GhostModule(c1→c2//2) → GhostModule(c2//2→c2) ──(+)── Output (c2)
     └──────────── shortcut (Conv 1×1 if c1≠c2, else Identity) ──────┘
```

The skip connection projects channels when `c1 ≠ c2`, ensuring valid residual addition.

**Benefit:** Residual gradient flow combined with Ghost efficiency.

---

### GhostC2f

A drop-in replacement for the standard `C2f` block using GhostBottleneck internals:

```
Input → cv1 → split into 2 chunks
               chunk[0] ──────────────────────────────────────────────┐
               chunk[1] → GhostBottleneck₁ → ... → GhostBottleneckₙ ─┤ cat → cv2 → Output
```

Supports the standard `n` repetition parameter for scaling depth.

**Benefit:** Replaces the heaviest backbone/neck blocks with a lightweight cascade.

---

### CustomCBAM

Convolutional Block Attention Module applying sequential **channel** then **spatial** attention. Channel dimensions are preserved (`c1 → c1`).

**Channel Attention:**
```
Input → AvgPool + MaxPool → shared FC bottleneck (reduction ratio r) → sigmoid → scale input channels
```

**Spatial Attention:**
```
Channel-scaled output → channel-wise Avg + Max → concat [B,2,H,W] → Conv(2→1, 7×7) → sigmoid → scale spatial positions
```

**Benefit:** Lets the model learn *which channels* and *which spatial regions* matter most, improving detection of small or partially occluded objects.

---

## Detection Head Modifications

Both detection branches in the `Detect` head have their standard `Conv` layers replaced with `GhostModule`:

| Branch | Original | Modified |
|--------|----------|----------|
| Box regression (`cv2`) | `Conv → Conv → Conv2d(4·reg_max)` | `GhostModule → GhostModule → Conv2d(4·reg_max)` |
| Classification (`cv3`) | `Conv → Conv → Conv2d(nc)` | `GhostModule → GhostModule → Conv2d(nc)` |

---

## Model Builder Integration

`tasks.py` was updated to:

- Register `GhostModule`, `GhostC2f`, `CustomGhostBottleneck`, and `CustomCBAM` in `base_modules` and `repeat_modules` frozensets.
- Apply **width-scaling** (`make_divisible`) to Ghost module output channels, enabling `n/s/m/l/x` model size variants.
- Handle **CBAM as channel-preserving** — input and output channels are always equal (`c2 = c1`), so CBAM can be inserted anywhere without reshaping.

---

## Architecture Data Flow

```
Input
  └→ Backbone  [GhostModule / CustomGhostBottleneck / GhostC2f]
       └→ Neck [optional Ghost layers + CustomCBAM attention]
            └→ Detect Head
                 ├─ cv2: GhostModule → GhostModule → Conv(4·reg_max)  [box]
                 └─ cv3: GhostModule → GhostModule → Conv(nc)          [class]
                              └→ Detection Output
```

---

## Using Custom Modules in YAML Configs

The new modules can be referenced by name in any model YAML file:

```yaml
backbone:
  - [-1, 1, GhostModule, [64, 3, 1]]
  - [-1, 3, GhostC2f, [128, True]]
  - [-1, 1, CustomCBAM, [16]]           # reduction ratio = 16
  - [-1, 1, CustomGhostBottleneck, [256]]
```

---

## Trade-offs

| Aspect | Impact |
|--------|--------|
| FLOPs | Reduced ~40–50% in Ghost-replaced layers |
| Parameters | Reduced in backbone, neck, and detection head |
| Detection quality | Improved for small/occluded objects via CBAM |
| Implementation complexity | Slightly higher — additional module registration and arg parsing |
| CBAM sensitivity | Accuracy depends on choosing an appropriate reduction ratio (`r`) |

---

## Base Version

- **Upstream:** [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) tag `v8.4.7`
- **Architecture:** YOLOv11
- **License:** Same as upstream (AGPL-3.0)
