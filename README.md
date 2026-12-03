# SkinReady Lite - Auto Skinning for Blender (free add-on: automatic weights for game characters)

[![Blender 4.2+](https://img.shields.io/badge/Blender-4.2%2B-orange)](https://github.com/mendbox/skinready-lite/releases/latest)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)
[![Latest release](https://img.shields.io/github/v/release/mendbox/skinready-lite)](https://github.com/mendbox/skinready-lite/releases/latest)

![SkinReady Lite: free auto skinning and automatic weights in Blender](docs/media/skinready-lite-cover.png)

SkinReady Lite is a free, open-source Blender add-on that makes the skin weights for a character with one button. Select the character meshes and the armature, press **Auto Skin**: every vertex gets weights, also on meshes with holes, overlapping shells and loose parts, where Blender's "With Automatic Weights" (bone heat) fails with "Bone Heat Weighting: failed to find solution for one or more bones". Lite skins characters of up to **15,000 vertices** per run: low-poly and stylized game characters. For Blender 4.2 LTS, 4.5 LTS and 5.x.

**Works on Windows, macOS and Linux.**

[Download the latest release](https://github.com/mendbox/skinready-lite/releases/latest)

**Get the full SkinReady: no vertex limit (AI-generated meshes, scans, high-poly characters), presets, Test Pose, weight Cleanup and a Unity / Unreal / Godot Engine Check → [Gumroad](https://mendbox.gumroad.com/l/skinready)**

## What Lite does

![SkinReady Lite skins a 9,509-vertex game character, then the character dances](docs/media/skinready-lite-demo.gif)
*Real SkinReady Lite output: Auto Skin with the Lite settings on the character's own mesh (shipped weights removed), then a Mixamo dance played on the new weights, no weight painting. The rig is used as downloaded; only the dance's thumb curves are removed (this download's thumb root joints are broken), so the thumbs ride with the hands. First frame: the weights. Model: [Dancer girl](https://skfb.ly/6Rs7C) by vaess, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

### Works where bone heat fails

![Blender automatic weights fail on a character with holes and loose parts; SkinReady weights every vertex](docs/media/skinready-bone-heat-fails.webp)
*SkinReady solves the weights on a solid voxel version of the character, so holes, overlapping shells, loose parts and non-manifold geometry do not stop it. The animation shows the full version on an AI-generated astronaut of 141,856 vertices: Blender's bone heat left every vertex without weights, SkinReady weighted all of them with the same rig. Lite runs the same solver on characters up to 15,000 vertices.*

### One click, one undo step

![Blender auto skinning in one click: select the meshes and the armature, press Auto Skin](docs/media/skinready-auto-skin.webp)
*Auto Skin runs in the background of Blender with a progress line. **Esc** cancels and leaves the mesh as it was. The weights are written in one undo step (Ctrl+Z, Cmd+Z on a Mac). Old vertex groups of the armature's bones are replaced, locked groups and other groups are kept, an Armature modifier is added if there is none.*

### Ready for game engines

At most **4 bones per vertex**, the limit of Unity, Godot and glTF, and every vertex adds up to exactly 1. Small separate parts (buttons, buckles, eyes) move as one piece and do not bend. Clothing meshes that lie close to the body take the weights of the body under them, so the layers do not poke through.

### Report

After every run the **Report** lists what was done and any warnings: bones outside the mesh, very short bones, an armature that does not sit inside the character. **Copy Report** puts the text on the clipboard for support.

## Lite vs Full

| Feature | Lite (free) | Full (paid) |
|---|:---:|:---:|
| Auto Skin: the same solver, progress, Esc, one undo step | yes | yes |
| Vertices per run (all selected meshes together) | up to 15,000 | no limit |
| Low-poly and stylized game characters | yes | yes |
| AI-generated meshes (Meshy, Tripo, Hunyuan3D, Rodin: 20,000 to 900,000 vertices), scans, high-poly characters | - | yes |
| Several meshes at once, clothing follows the body, rigid loose parts | yes | yes |
| At most 4 bones per vertex (game engines) | yes | yes |
| Presets: Sharp Joints, Soft, Hard Surface (robots and armour) | - | yes |
| Influence Limit: Unlimited (smoother capes and cloth in Blender) | - | yes |
| Advanced solver settings (grid, hole closing, limb isolation) | - | yes |
| Test Pose: Arms, Reach, Step, Twist, Restore Pose | - | yes |
| Cleanup: Smooth, Limit, Clean Tiny, Normalize, Fill Unweighted, Select Problems | - | yes |
| Engine Check for Unity, Unreal, Godot with Fix and Fix All | - | yes |
| Skirts & Cloaks (Experimental) | - | yes |
| Report and Copy Report | yes | yes |
| Windows, macOS, Linux | yes | yes |

![The full SkinReady panel: presets, Test Pose, Cleanup and Engine Check](docs/media/skinready-panel.webp)
*The full version's panel. Lite has the Armature field, the Auto Skin button and the Report.*

### Why 15,000 vertices

Blender counts a vertex once per sharp edge and UV seam, so a flat-shaded low-poly character of 6,000-7,000 triangles shows 12,000-14,000 vertices after import. In our test set the hand-made game characters have 1,700 to 13,700 vertices and all fit into Lite. AI-generated meshes start at about 20,000 vertices and go up to 900,000; scans start at about 28,000. Those need the full version. The panel shows the vertex count of your selection next to the limit before you press the button.

## Install (Blender 4.2 and newer)

1. Download `skinready_lite-1.0.0.zip` from [Releases](https://github.com/mendbox/skinready-lite/releases/latest). **Do not unzip it.** Safari on macOS unzips downloads automatically: turn off "Open safe files after downloading" in Safari settings, or use another browser.
2. **Edit > Preferences > Get Extensions**, arrow menu at the top right, **Install from Disk**, pick the zip.
3. In the 3D Viewport press `N` and open the **SkinReady Lite** tab.

Lite and the full SkinReady can be installed at the same time: each has its own sidebar tab, and Lite does not touch the full version's settings.

## How to use

1. Object Mode. Select the character meshes (one or many).
2. Pick the armature in the **Armature** field, or select it together with the meshes.
3. Press **Auto Skin**. With several meshes, the **Body** field says which one is the body (empty: the mesh with the most vertices).
4. Pose a bone in Pose Mode to check the result. One undo step brings the old weights back.

Time: a few seconds to about a minute. Measured: a 6,752-vertex character with 65 bones takes 40-65 s on an old computer.

## Platforms

Works on Windows, macOS and Linux. Pure Python and numpy, no compiled parts. Blender 4.2 and newer, including 5.x. Offline: no internet, no AI service, no other software.

## What it does NOT do

- It does not make the rig. Bring your own armature (your own, Rigify, a Mixamo-style skeleton) and fit the bones inside the character.
- A selection of more than 15,000 vertices is refused with a message; nothing is changed. Skin it with the full version.
- A rig that sits outside the mesh gives weaker weights; the Report warns about it.
- No weight mirror, no export presets, no bone renaming for engines.

## License

GPL-3.0-or-later.

## Support

support@mendboxstudio.com. Update notices and new add-ons by email: https://mendboxstudio.com/updates

---

**AI meshes, scans and high-poly characters, presets, Test Pose, Cleanup and Engine Check: get the full SkinReady → [Gumroad](https://mendbox.gumroad.com/l/skinready)**
