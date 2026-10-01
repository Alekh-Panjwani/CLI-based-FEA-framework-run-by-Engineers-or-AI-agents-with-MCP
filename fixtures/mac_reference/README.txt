fixtures/mac_reference - the owner's Mac reference for the tracked beam project
================================================================================
mesh.msh                              The mesh the Mac solved (Gmsh format 4.1, ASCII, 13296 nodes,
                                      physical groups FIXED_END, LOAD_FACE, BODY). It is the mesh file
                                      projects/beam_cantilever/runs/my_first_run/mesh.msh of the Mac,
                                      which git ignores; it is kept here as a fixture on purpose.
beam_cantilever_my_first_run.json     The numbers the Mac got from it (see the file).

Why it exists: a tetrahedral mesh built by Gmsh is not guaranteed to be identical on two platforms, so
a Windows result computed on a Windows-built mesh can only be compared with the Mac within a
tolerance. Solving THIS mesh on Windows is a same-input comparison: it isolates the solver,
pygccx and the file handling from the mesher.

The file must stay byte-exact (.gitattributes marks *.msh as -text so no line-ending conversion
happens on a Windows checkout). Its sha256 is recorded in the JSON file and checked by T10.
Nothing in the pipeline reads this folder.
