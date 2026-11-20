# Five-point accuracy criterion

Use an absolute decrease of at least 5.0 official RULER points from the
all-kept sparse FA4 dense reference for each baseline. Keep the paired
95% intervals as descriptive uncertainty. The search still requires
physical sparsities within 1.0 percentage point for a joint operating
point.

The user changed the criterion while the first target was still running.
The first attempt is allowed to finish this target and its count-only
calibration. Start a new frozen attempt. Inherit the 95% nominal target
only if every shard and calibration receipt is complete and matched.
Recompute its official scores and apply the five-point rule before
choosing the next target. The new rule applies to every evaluated point.
Other execution, calibration and search settings are inherited.
