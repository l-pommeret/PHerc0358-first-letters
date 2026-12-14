#!/bin/bash
# final2.sh : neutral set, meshes, official-tool check, copies to /workdir
PY=/people/pommeret/vesuvius/venv-ink-leguin/bin/python; S=/dev/shm/pommeret_fable0358_geom/scripts; cd /dev/shm/pommeret_fable0358_geom; O=/workdir/pommeret/ink0306/prix_out/fable0358_geom
$PY $S/mkneutral.py && NEUTRAL_Q64=1 $PY $S/neutral.py private/neutral_spec_PRIVATE.json | tail -1
N1="Mesh X5b (fable0358_x5b), bit for bit, plus the parts of the same face followed outwards by the pile follower of fable0358_geom (CT only, no ink input) and SUPPORTED: measured air->papyrus face or joint that is an anchor of a passed ordered return test, or lies nearer than 200 px to X5b or to an anchor, plus the contact bridges of at most 30 px between such faces (positions carried by the CT layering there). Supported does not mean proven: on withheld parts of X5b the measured faces nearer than 200 px fall back on X5b within 2 voxels for 89-92 percent of their points, the faces of cells passing the return test for 66 percent. New part not re-flattened as a whole: chart of the exploration surface of fable0358_deroule moved along its normals."
$PY $S/export_tifxyz.py keep/Gc_geo.npz surfaces PHerc0358_siteB_X5b_geom_soutenu --status 1,2,3,5 --note "$N1" | tail -1
$PY $S/export_tifxyz.py keep/Gx_geo.npz surfaces PHerc0358_siteB_X5b_geom_tout_y_compris_non_soutenu --status 1,2,3,4,5,6,7 --note "EVERYTHING followed from X5b by the pile follower of fable0358_geom, including measured faces that are NOT supported and parts only carried by the CT layering under contact (lamella not proven). $N1" | tail -1
mkdir -p $O/{surfaces,examen,planches,evidence,neutral,private,maps,logs}
cp -r surfaces/*.tifxyz $O/surfaces/; cp examen/* $O/examen/; cp planches/* $O/planches/; cp evidence/* $O/evidence/; cp neutral/* $O/neutral/; cp private/* $O/private/; cp logs/*.txt logs/*.log $O/logs/ 2>/dev/null
cp keep/Gc_*.npz keep/Gx_*.npz $O/maps/
echo FINAL2_DONE; du -sh $O
