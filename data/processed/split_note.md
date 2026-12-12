# Split note

Seed 382. After dropping exact duplicate `ascii_art` strings and keeping the first copy, 3,485 drawings remain. `split.csv` is `id,split` for those rows. `id` is `0` … `3484` in the order the rows were kept. `split` is `train` or `test`.

Every URL other than `https://huggingface.co/datasets/apehex/ascii-art` stays on one side. Each apehex drawing is assigned on its own. Apehex rows are shuffled with seed 382.

## Counts

| Class | Train | Test |
| --- | ---: | ---: |
| animals & natural | 890 | 222 |
| objects | 609 | 152 |
| smileys & people | 509 | 127 |
| activity | 374 | 94 |
| travel & places | 324 | 81 |
| food & drink | 53 | 13 |
| symbols | 30 | 7 |
| **Total** | **2,789** | **696** |

The test share is 696 / 3,485 (19.97%). Every class is on both sides. Symbols test is 7. Food & drink test is 13.

## Pages moved

Train:

- astrology (11), `https://asciiart.website/index.php?art=religion/astrology`
- apples (13), `https://asciiart.website/index.php?art=food%20and%20drink/apples`
- chocolate (3), `https://asciiart.website/index.php?art=food%20and%20drink/chocolate`

Test:

- linux (3), `https://asciiart.website/index.php?art=logos%20and%20insignias/linux`
- signs (2), `https://asciiart.website/index.php?art=objects/signs`
- no smoking (1), `https://asciiart.website/index.php?art=logos%20and%20insignias/no%20smoking`
- beer (8), `https://asciiart.website/index.php?art=food%20and%20drink/beer`
- ice cream (4), `https://asciiart.website/index.php?art=food%20and%20drink/ice%20cream`

Plus one apehex drawing on each small class. Shuffle that class's apehex rows with seed 382 and take the first:

- symbols: id `1981`, category-3 `recycle`
- food & drink: id `1856`, category-3 `pizza`

The other 19 apehex symbols stay in train. The other 37 apehex food drawings stay in train.

The remaining non-apehex pages go whole, largest page first. A page goes to test only when every class on it stays at or under that class's test target (222, 152, 127, 94, 81, 13, 7). Those pages already meet the five larger targets, so no further apehex drawing moves. Every remaining apehex drawing stays in train.
