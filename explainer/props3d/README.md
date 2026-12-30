# Realistic 3D objects for the Shorts

Every object in the videos is a real 3D model built by code and path traced in Blender, then stored as a short
transparent clip. The channel owner rejected flat / cartoon drawings: **everything must look like a photo of a real thing.**

- `kit.py` materials, shapes, studio light, camera. `render.py` commands. `props_*.py` the objects. `tex/` printed textures (PNG).
- Run with Blender's Python: `"S:/Leo Factory/work/b3d/venv/Scripts/python.exe" render.py sheet out.png name1,name2 --size 480`

## Rules for an object
1. `@prop("name", ...)` on a function that builds the model at about 2 units tall or wide, facing the camera (camera looks along +y,
   so the front of the object faces -y), z up. The floor, light, camera and framing are automatic (`fit_camera` fills the picture).
2. It returns `anim(u)` (u from 0 to 1) if something moves, else nothing.
   `swing=18..28` turns the object left and right (good default for things that do not run); add `yaw=` for a 3/4 view.
   `loop=True` for mechanisms: u=1 must look exactly like u=0 (whole turns, whole teeth). Never set absolute randomness inside anim.
3. `ground=False` for things in the air or in space. `blend="add"` only for pure light on black (fire).
4. Realism comes from: correct proportions; bevelled edges everywhere (nothing razor sharp); seams, screws, vents, buttons, labels;
   the right material for each part (use the ones in kit.py first); a little wear or unevenness; no pure white or pure black surfaces,
   no saturated toy colours unless the real thing has them; small details at the right size.
5. No real brand names or logos. Invented or generic text only.
6. Nothing is downloaded. Pictures (screens, labels, dials, printed cards) are drawn with pycairo in the main venv
   (`S:/Leo Factory/.venv/Scripts/python.exe`, `explainer/typo.py` for text, Tamil works) and saved to `tex/<name>.png`,
   or drawn with PIL/numpy inside the prop.
7. Fast: building < 5 s, one 480 px view < 3 s. Curves as meshes, instances (`copies`, `ring`) instead of duplicates.

## From model to video
1. `python make_library.py [names] --jobs 3` (main venv, laptop with a graphics card) renders and packs the clips into `work/library`.
2. `python send_library.py` sends new or re-made ones to Drive `0_library/props`.
3. Run the GitHub workflow with `library = yes`: Drive → private Kaggle dataset `sab-library`, used by every render.
The videos themselves are made in the cloud (`explainer/reel.py` on Kaggle); the laptop is only needed to add new objects.
Textures (`tex/`) are not in git: copy them from Drive `0_library/source/tex`. New object names also go into `OBJECTS` in `world_writer.py`.
