# Filming guide: 20 scenes, two takes each

`scenes.csv` lists the scenes, and `prompts/` holds the caption that Cosmos gets for each. Save the videos in this folder.
Git ignores them; don't force-add them. **Start with `desk_cup` alone**: one scene is enough for the pilot.

## Camera settings
- **Landscape, 4K, 24 fps, HDR off.** The prepare script rejects HDR, portrait and other frame rates (48 and 120 fps are fine).
  - iPhone: *Settings → Camera → Record Video*. Choose 4K at 24 fps and turn **HDR Video** off. If your model has them, turn **Lock Camera** on and
    **Enhanced Stabilization** off. Leave Action mode off.
  - Samsung: *Camera settings → Advanced video options*, turn **HDR10+ videos** off. Choose 24 fps in Pro Video mode.
- **Lock focus and exposure.** On an iPhone, touch and hold the picture until AE/AF LOCK appears.
- Use the main (1×) camera. Clean the lens. No filters, and no digital zoom.
- Copy the original files (cable, AirDrop or a cloud drive's "original" option). Messaging apps recompress video.

## For every scene
- **Film 20 s per take.** The scripts use 16 s.
- **Keep the motion going from the first second to the last.** Cosmos sees only the first 5 frames, a fifth of a second, so the motion
  has to be under way by then. Repeat the action for the whole take. Slow to medium speed is best.
- **Two takes, same framing.** Don't move the tripod between them. Just start the action again, or wait a minute for wind and water.
  For the moving-camera scenes, start the second take somewhere else along the path.
- **Turn off location** for the camera, or keep the videos out of anything public: phones store GPS coordinates in every clip.
  On an iPhone: *Settings → Privacy & Security → Location Services → Camera → Never*.
- **No faces, no readable licence plates, no other private information.** Hands are fine. FarmShare doesn't allow personal data, and Cosmos's
  safety filter pixelates faces, which would spoil the clip.
- Prefer daylight and textured objects and backgrounds. A blank wall has no fine detail to lose.

## Shot list
Swap anything you don't have. **If what you film differs from `scenes.csv`** (a blue mug instead of a white one), the captions must change
too, or the model is told to draw something else.

| | Scene | What to film | Camera |
|---|---|---|---|
| 1 | `desk_cup` | A hand slides a white mug back and forth on a wooden desk, notebook and pen behind | Tripod |
| 2 | `book_stack` | Two hands stack hardcover books one by one | Tripod |
| 3 | `page_turn` | A hand turns the pages of a thick book, one after another | Tripod, from above |
| 4 | `orange_roll` | An orange rolled from hand to hand on a checked tablecloth | Tripod |
| 5 | `ball_bounce` | A tennis ball kept bouncing on concrete, brick wall behind | Tripod, low |
| 6 | `tap_rinse` | A red apple turned under a running tap | Tripod |
| 7 | `rice_stir` | Dry rice stirred slowly with a wooden spoon | Tripod, from above |
| 8 | `towel_fold` | A striped towel folded, unfolded, folded again | Tripod |
| 9 | `key_pendulum` | Keys swinging on a string in front of a bookshelf | Tripod |
| 10 | `fan_ribbons` | Six paper strips fluttering in front of a desk fan | Tripod |
| 11 | `toy_car` | A hand pushes a red toy car along a patterned rug and back | Tripod, low |
| 12 | `street_far` | Traffic from far away and high up, for example a parking garage | Tripod |
| 13 | `tree_wind` | A leafy tree crown in the wind | Tripod |
| 14 | `bush_close` | Small leaves of a bush, filling the frame | Tripod |
| 15 | `fountain` | A fountain running | Tripod |
| 16 | `water_ripples` | Ripples on a pond | Tripod |
| 17 | `flag_wind` | A flag waving | Tripod |
| 18 | `shelf_pan` | A full bookshelf | Slow pan, left to right |
| 19 | `facade_pan` | A sandstone building with arches | Slow pan, left to right |
| 20 | `path_walk` | An empty footpath | Handheld, walking forward |

Save each scene as `{scene}_1.mov` and `{scene}_2.mov`, for example `desk_cup_1.mov`. For another extension, edit `scenes.csv`.

## After filming
In `scenes.csv`:
- `start_a`: the second in take 1 where the first sentence of the prompt begins, for example the start of a push to the right. Leave 16 s after it.
  Take 2 only sets the chance level, so `start_b` can stay 0.
- `center_y`: only for portrait takes. It cuts out a landscape strip centered at this height, from 0 (top) to 1 (bottom). Landscape is
  better, because it leaves more pixels to average away the camera's compression.

Then check the files (needs ffmpeg). Scenes count from 0 here, so scene 1 is `--scene 0`:

```bash
python scripts/10_prepare_clips.py --scenes takes/scenes.csv --root data/video --scene 0
```

It names every problem it finds. Leave out `--scene 0` to check all scenes. Copy the folder to FarmShare with:

```bash
rsync -av --progress takes/ SUNETID@dtn.farmshare.stanford.edu:/scratch/users/SUNETID/spectral/takes/
```
