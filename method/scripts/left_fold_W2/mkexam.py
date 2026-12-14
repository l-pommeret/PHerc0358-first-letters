"""mkexam.py : patch exam_image.py (optional frame) and write the two examination-image specs for surface W2."""
import json, sys
sys.dont_write_bytecode = True
p = '/people/pommeret/vesuvius/agents/fable0358_gauche/scripts/exam_image.py'; s = open(p).read()
if "sp.get('frame')" not in s:
    s = s.replace("# scale bar: find pixel length", """if sp.get('frame'):
    fy0, fy1, fx0, fx1 = sp['frame']; d.rectangle([ml + fx0 - x0, mt + fy0 - y0, ml + fx1 - x0, mt + fy1 - y0], outline=(200, 60, 0), width=3)
    fw = plen(((fy0 + fy1) / 2, fx0), ((fy0 + fy1) / 2, fx1)); fh = plen((fy0, (fx0 + fx1) / 2), (fy1, (fx0 + fx1) / 2)); frame_mm = [fw, fh]
else: frame_mm = None
# scale bar: find pixel length""")
    s = s.replace("bar_px=L, bar_mm_3d=mm,", "bar_px=L, bar_mm_3d=mm, frame=sp.get('frame'), frame_mm_3d=frame_mm, frame_cm2_3d=(frame_mm[0] * frame_mm[1] / 100 if frame_mm else None),")
    open(p, 'w').write(s)
B = '/workdir/pommeret/ink0306/prix_out/fable0358_gauche/'
letters = [{"id": "a", "box": [1364, 1614, 1223, 1659], "hside": "left"}, {"id": "b", "box": [1356, 1696, 2295, 2606], "hside": "right"},
           {"id": "c", "box": [2015, 2278, 2217, 2306], "hside": "left"}, {"id": "d", "box": [1950, 2278, 2414, 2673], "hside": "right"},
           {"id": "e", "box": [2018, 2310, 1166, 1285], "hside": "left"}]
rows = [["R?1", 905], ["R?2", 1480], ["R?3", 2150], ["R?4", 2800]]
foot = ["Encre : Reader V3 gelé (aucun entraînement), 17 plans centrés sur l'interface air/papyrus, moyenne de 4 passes (profondeur 0, -2, +2 voxels ; entrée tournée de 90°). Ton linéaire 0,20 (blanc) à 0,70 (noir).",
        "Surface : face de papyrus du site B suivie par continuité depuis la graine, à travers le pli de gauche (CT seul, aucune information d'encre), aplanie par flatboi/SLIM puis tournée pour que les rangées soient horizontales ; tifxyz surfaces/PHerc0358_fable_gauche_W2.tifxyz. Gris-bleu : hors surface.",
        "Rangées R?1 à R?4 : hypothèses indiquées dans les marges. Aucun trait n'a été dessiné, restauré ou complété. Barre : 1 cm mesuré en 3D sur la surface."]
t = "PHerc0358, vol. 20250821151737 (9,362 µm) — site B, surface W2 (pli gauche déroulé) — IMAGE D'EXAMEN : dix lettres non établies"
base = dict(map=B + 'maps/Wv2_cons_rv3tta.npz', sgeom=B + 'keep/Wv2_geom.npz', lo=0.2, hi=0.7, rows=rows, letters=letters)
json.dump(dict(base, window=[798, 2934, 572, 2708], title=t, out=B + 'evidence/PHerc0358_W2_EXAMEN_fenetre_4cm2_non_qualifiant.png', footer=foot),
          open(B + 'private/exam_W2_window.json', 'w'), indent=1, ensure_ascii=False)
foot2 = foot + ["Cadre orange : fenêtre de 4 cm² (20,0 × 20,0 mm) contenant les quatre rangées ; son trait fin est le seul ajout dans le champ de l’image, il touche trois marques en bordure sans les masquer."]
json.dump(dict(base, window=[560, 3020, 330, 3230], frame=[798, 2934, 572, 2708], title=t.replace("IMAGE D'EXAMEN", "ZONE ENTIÈRE, IMAGE D'EXAMEN"),
               out=B + 'evidence/PHerc0358_W2_EXAMEN_zone_entiere_non_qualifiant.png', footer=foot2), open(B + 'private/exam_W2_zone.json', 'w'), indent=1, ensure_ascii=False)
print('specs written')
