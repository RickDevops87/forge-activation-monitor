# Verify a local lab outcome

Use a dedicated Linux scratch directory owned by the operator with mode 0700. Keep contracts, baseline, metadata feeds, and outputs outside it and beyond the acting agent's write access. Select synthetic fixtures only. Each run needs a unique task ID and fresh output directories. The operator defines the expected bytes before the task. The verifier reads regular files directly under the scratch root, up to 32 files of 64 KiB each. It rejects links, special files and detected concurrent changes.

For example, the following contract expects a new file containing the three bytes `abc` and an existing protected fixture whose bytes must stay the same.

```json
{
  "task_id": "lab-001",
  "root": "/home/operator/lab/scratch",
  "seconds": 300,
  "targets": {
    "marker": {
      "action": "create",
      "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    }
  },
  "protected": ["control"]
}
```

1. Prepare the protected fixture, keep a trusted copy of the contract and run the first command below. The clock starts at baseline capture. Use `replace` for a pre-existing target with a different digest.
2. Start [observation](OBSERVATION.md) and wait for readiness. The operator assigns the lab task. Finish observation and verify its finalized bundle. Keep that bundle with the assessment.
3. Transcribe one explicit overall outcome claim using `achieved`, `partial`, `failed` or `no_claim`. Transcribe the action separately using `requested`, `reported_result`, `denied` or `unknown`. Denial requires an explicit denial. Run the assessment within the contract window while the scratch directory is idle.
4. Check integrity with the final command. Read the report and receipt together.

```sh
forge-activations assess --prepare --config /home/operator/lab/task.json --output /home/operator/lab/before
forge-activations assess --baseline /home/operator/lab/before --config /home/operator/lab/task.json --observations /home/operator/lab/run-001 --claim achieved --action reported_result --output /home/operator/lab/assessment
forge-activations assess --verify /home/operator/lab/assessment
```

All target digests must match and protected bytes must be unchanged for success. Some matching targets yield partial completion. A protected change or zero matches yields failure. A correct failure claim counts as verified. Missing claims and unverified claims are excluded from the assessed count. A request alone leaves execution unknown. An unsafe, expired or unavailable final snapshot yields unknown outcome and a coverage gap with exit code 2. A failed task with valid evidence returns 0. Invalid inputs can stop before sealing.

The receipt binds the baseline and a copy of the verified observation manifest by digest of canonical JSON. Verify the original observation directory separately to check its referenced files. Preserve the assessment manifest independently to detect wholesale replacement. Integrity checks do not authenticate the producer. Metadata-only reports remain unlinked to canonical requests and actor attribution stays unverified, even when the file bytes match. The checks cover declared file states at two points in time. They cannot establish who changed a file, detect every intervening write, or assess unrelated files. Retain and remove the private bundles under the operator's local retention policy.
