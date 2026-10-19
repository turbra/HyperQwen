# Exclusive GPU setting

The GPU Operator's cluster-wide default remains `config.yaml`, which advertises
four time-sliced GPU replicas. The HyperQwen cutover adds one named configuration
without `sharing` and selects it only on the RTX 3090 node. The original
configuration is retained for rollback.

Set `GPU_NODE` to the intended node name before using these commands. Do not
apply the label to other nodes.

```bash
oc -n nvidia-gpu-operator patch cm nvidia-device-plugin-config \
  --type=json --patch-file=openshift/gpu/exclusive-config-patch.json
oc label node "$GPU_NODE" nvidia.com/device-plugin.config=exclusive-3090 --overwrite
```

Wait for the device plugin and GPU Feature Discovery to load the selected
configuration. Confirm their effective `/config/config.yaml` has no sharing
resources, then check the node. A product label alone does not prove exclusive
access.

```bash
oc get node "$GPU_NODE" -o json | jq '{
  selected: .metadata.labels["nvidia.com/device-plugin.config"],
  sharing: .metadata.labels["nvidia.com/gpu.sharing-strategy"],
  replicas: .metadata.labels["nvidia.com/gpu.replicas"],
  capacity: (.status.capacity | with_entries(select(.key | test("nvidia.com/")))),
  allocatable: (.status.allocatable | with_entries(select(.key | test("nvidia.com/"))))
}'
```

The required state is `selected=exclusive-3090`, `sharing=none`, one GPU
replica, exactly one allocatable `nvidia.com/gpu`, and no positive shared-GPU
capacity. Also verify the previous predictor is stopped and `nvidia-smi`
reports no compute processes with VRAM released before deploying HyperQwen.

To restore the unchanged cluster-wide default after stopping HyperQwen:

```bash
oc label node "$GPU_NODE" nvidia.com/device-plugin.config-
```

Wait until the effective device-plugin configuration returns to the default
four-replica time-slicing setting and the node advertises four allocatable
`nvidia.com/gpu`. Only then resume the previous predictor if rollback is needed.
