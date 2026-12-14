"""mkexam.py : specs of the two examination images on the joined surface WL (titles say that ten letters are not established)."""
import json, sys
sys.dont_write_bytecode = True
B = '/workdir/pommeret/ink0306/prix_out/fable0358_avantbeta/'
letters = [{"id": "a", "box": [1349, 1583, 2485, 2921], "hside": "left"}, {"id": "b", "box": [1350, 1690, 3557, 3865], "hside": "right"},
           {"id": "c", "box": [1998, 2276, 3465, 3569], "hside": "left"}, {"id": "d", "box": [1943, 2274, 3674, 3946], "hside": "right"},
           {"id": "e", "box": [2007, 2305, 2434, 2551], "hside": "left"}, {"id": "f", "box": [2015, 2310, 1342, 1632], "hside": "right"},
           {"id": "g", "box": [2672, 2947, 1144, 1490], "hside": "right"}]
rows = [["R?2", 1470], ["R?3", 2150], ["R?4", 2790]]
foot = ["Encre : Reader V3 gelé (aucun entraînement), 17 plans centrés sur l'interface air/papyrus, moyenne de 4 passes (profondeur 0, -2, +2 voxels ; entrée tournée de 90°). Ton linéaire 0,20 (blanc) à 0,70 (noir).",
        "Surface : WL = surface W2 de fable0358_gauche (flanc inférieur du pli, rangées 1 à 4) réunie au flanc supérieur du même pli, suivi par continuité de la face à l'air depuis le flanc de la rangée 2 jusqu'aux rangées 3 et 4 (CT seul, aucune information d'encre) ; un seul aplanissement flatboi/SLIM ; tifxyz surfaces/PHerc0358_fable_avantbeta_WL.tifxyz. Gris-bleu : hors surface. La bande de la charnière (entre les signes f, g et le reste des rangées) et les trous sont interpolés.",
        "Rangées R?2 à R?4 : hypothèses indiquées dans les marges. Les signes f et g, à gauche de la charnière, sont nouveaux et NON relus à l'aveugle. Aucun trait n'a été dessiné, restauré ou complété. Barre : 1 cm mesuré en 3D sur la surface."]
t = "PHerc0358, vol. 20250821151737 (9,362 µm) — site B, surface WL (pli déroulé aux rangées 3 et 4) — IMAGE D'EXAMEN : dix lettres non établies"
base = dict(bar_yc=2480, bar_xc=3000, frame_yc=2480, frame_xc=3000, map=B + 'maps/WL_cons_rv3tta.npz', sgeom=B + 'keep/WL_geom.npz', lo=0.2, hi=0.7, rows=rows, letters=letters)
win = [1332, 2945, 1133, 3946]
json.dump(dict(base, window=win, title=t, out=B + 'evidence/PHerc0358_WL_EXAMEN_fenetre_4cm2_non_qualifiant.png', footer=foot), open(B + 'private/exam_WL_window.json', 'w'), indent=1, ensure_ascii=False)
foot2 = foot + ["Cadre orange : fenêtre rectangulaire de 4 cm² (26,3 × 15,1 mm nominaux ; 4,00 cm² estimés en 3D) contenant les rangées 2, 3 et 4 depuis les nouveaux signes du flanc jusqu'à Υ, Α et Ν ; son trait fin est le seul ajout dans le champ de l'image."]
json.dump(dict(base, rows=[["R?1", 895]] + rows, window=[560, 3200, 150, 4500], frame=win, title=t.replace("IMAGE D'EXAMEN", "ZONE ENTIÈRE, IMAGE D'EXAMEN"),
               out=B + 'evidence/PHerc0358_WL_EXAMEN_zone_entiere_non_qualifiant.png', footer=foot2), open(B + 'private/exam_WL_zone.json', 'w'), indent=1, ensure_ascii=False)
print('specs written')
