#!/usr/bin/env bash
# Survey a Slurm cluster for what cluster.local.env needs: partitions, Slurm account limits,
# Python modules, and -- the license part -- whether VASP and a POTCAR
# library are visible to you. Read-only; safe to run on a login node.
#   bash check_cluster.sh 2>&1 | tee cluster_report.txt
set -u

hr() { printf '\n==== %s ====\n' "$1"; }

hr "identity"
id
hostname

hr "your VASP group membership"
if id -nG | tr ' ' '\n' | grep -qix 'vasp'; then
    echo "YES: you are in the 'vasp' group"
else
    echo "NO: 'vasp' not in your groups (some sites gate VASP this way; ask your cluster support)"
fi
getent group vasp 2>/dev/null | cut -c1-200 || echo "(no 'vasp' group defined here)"

hr "VASP modules"
module -t avail 2>&1 | grep -i vasp || echo "(no module named *vasp*)"
# Lmod has `spider`; Environment Modules does not.
module spider vasp 2>/dev/null | head -40 || true

hr "VASP binaries already on PATH"
command -v vasp_std vasp_gam vasp_ncl 2>/dev/null || echo "(none)"

hr "candidate VASP / POTCAR directories (depth-limited)"
for root in /opt /apps /software /sw /share/apps /work/apps /cm/shared/apps /cm/shared /usr/local; do
    [[ -d "$root" ]] || continue
    timeout 60 find "$root" -maxdepth 4 \( -iname '*vasp*' -o -iname 'potpaw*' -o -iname '*potcar*' \
        -o -iname 'PBE.54' -o -iname 'PBE.64' \) 2>/dev/null | head -30
done
echo "(directories listed but not readable mean they are license-restricted)"

hr "Slurm partitions"
sinfo -s 2>&1 | head -40

hr "partitions: CPUs, memory, time limit"
sinfo -o '%P %c %m %l %G' 2>&1 | sort -u | head -40

hr "your Slurm associations (accounts / partitions / QOS)"
sacctmgr -nP show assoc user="$USER" format=account,partition,qos,maxwall 2>&1 | head -20

hr "python / conda modules"
module -t avail 2>&1 | grep -iE '^(python|anaconda|miniconda|miniforge|conda|mamba)' || echo "(none found)"
python3 --version 2>&1

hr "MPI modules"
module -t avail 2>&1 | grep -iE '^(openmpi|intel|impi|mpich|oneapi)' | head -20

hr "filesystems"
df -h "$HOME" "$PWD" 2>/dev/null
echo
echo "Done. Fill cluster.local.env from this report (template: cluster.local.env.example)."
