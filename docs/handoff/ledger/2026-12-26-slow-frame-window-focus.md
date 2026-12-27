# A window brought back on a slow screen keeps its focus

Shell gave a restored window 2 s to have its content drawn and then dropped its focus
(`[launcher.focus.cancel] reason=deadline`). Without a GPU and with 30 windows open one
frame takes up to 1.9 s, so the window came back but got no keyboard. The CI step "Every
program row in use" failed on it in 3 of the 11 finished merge queue runs of 26 December that reached
it. In one of them the content was ready at the very poll that gave up (`content=ready turns=1
elapsed=2016`). The wait is now 10 s. A person's own focus, workspace switch or minimize
still cancels it at once.
