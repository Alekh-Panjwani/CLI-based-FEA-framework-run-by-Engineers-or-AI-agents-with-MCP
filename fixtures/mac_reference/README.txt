fixtures/mac_reference - the owner's Mac reference for the tracked beam project
================================================================================
mesh.msh                              The mesh the Mac solved: a guided HEX mesh (100 x 5 x 5 divisions,
                                      2500 hex20 elements, 13296 nodes, 4 mm; Gmsh format 4.1, ASCII,
                                      physical groups FIXED_END, LOAD_FACE, BODY). It is the mesh file
                                      projects/beam_cantilever/runs/my_first_run/mesh.msh of the Mac,
                                      which git ignores; it is kept here as a fixture on purpose.
mesh_state.json                       The mesh state of that mesh (mesher hex, divisions, node count);
                                      the tests copy it next to the mesh so the run folder is consistent.
beam_cantilever_my_first_run.json     The numbers the Mac got from it (see the file).

Why it exists: a tetrahedral mesh built by Gmsh is not identical on two platforms (the same Gmsh 4.15.2
built 13155, 13165 and 13213 nodes for the same 5 mm case on three machines), so a Windows result
computed on a Windows-built tet mesh can only be compared with the Mac within a tolerance. Solving
THIS mesh on Windows is a same-input comparison: it isolates the solver, pygccx and the file
handling from the mesher.

The file must stay byte-exact (.gitattributes marks *.msh as -text so no line-ending conversion
happens on a Windows checkout). Its sha256 is recorded in the JSON file and checked by T10.
Nothing in the pipeline reads this folder.
