"""Draw the circuits used in the paper with Qiskit's matplotlib drawer (shown for 3-4 qubits for legibility; the
experiments use 6 qubits, 3 for amplitude encoding).  Usage: python src/circuit_diagrams.py --paper paper/analysis --png outputs/circuits"""
import argparse, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from circuit_study import circuit

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--paper", default="paper"); ap.add_argument("--png", default=""); a = ap.parse_args()
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes, StatePreparation
    k = 3; S = {"fontsize": 11, "subfontsize": 8}
    panels = [
        ("(a) Angle encoding: $\\bigotimes_i R_Y(b x_i)$ (no entanglement)", circuit("angle", k)),
        ("(b) Angle encoding + CNOT ladder after the data (kernel unchanged)", circuit("angle_cx_after", k)),
        ("(c) Data re-uploading: $[R_Y(b x_i);$ CNOT ladder$]\\times 2$ (entanglement between data layers)", circuit("reupload_lin", k)),
        ("(d) ZFeatureMap, reps 2: $[H;\\,P(2bx_i)]\\times 2$ (interference, no entanglement)", circuit("z2", k).decompose()),
        ("(e) ZZFeatureMap, full, reps 1: $H$; $P(2bx_i)$; CX-$P(2\\phi_{ij})$-CX, $\\phi_{ij}=(\\pi-bx_i)(\\pi-bx_j)$", circuit("zz_full1", k).decompose()),
    ]
    amp = QuantumCircuit(3); v = ParameterVector("v", 0); amp.append(StatePreparation([1 / 8 ** 0.5] * 8, label="StatePrep(v)"), [0, 1, 2])
    panels.append(("(f) Amplitude encoding of $v=(b(x-\\pi/2),1,0)/\\|\\cdot\\|$ on 3 qubits", amp))
    x = ParameterVector("x", k); ku = QuantumCircuit(k, k); zz = ZZFeatureMap(k, reps=1)
    ku.compose(zz.assign_parameters(list(x)), inplace=True); ku.barrier()
    xp = ParameterVector("x'", k); ku.compose(zz.assign_parameters(list(xp)).inverse(), inplace=True); ku.barrier(); ku.measure(range(k), range(k))
    panels.append(("(g) Kernel estimation (compute-uncompute): $K(x,x')=\\Pr[0\\cdots0]$ of $U^\\dagger(x')U(x)|0\\rangle$", ku))
    vqc = QuantumCircuit(k); vqc.compose(ZZFeatureMap(k, reps=1), inplace=True); vqc.barrier(); vqc.compose(RealAmplitudes(k, reps=2), inplace=True); vqc.measure_all()
    panels.append(("(h) VQC: ZZFeatureMap (reps 1) + RealAmplitudes (reps 2, reverse-linear CNOTs), parity readout", vqc.decompose()))
    os.makedirs(a.paper, exist_ok=True); files = []
    for i, (title, qc) in enumerate(panels):
        fig = qc.draw("mpl", fold=-1, style={"fontsize": 11, "subfontsize": 8})
        fig.suptitle(title, fontsize=11, x=0.02, ha="left"); fn = os.path.join(a.paper, f"fig_circuit_{chr(97 + i)}.pdf"); fig.savefig(fn, bbox_inches="tight"); files.append(fn)
        if a.png: fig.savefig(os.path.join(a.png, f"circuit_{chr(97 + i)}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    print("\n".join(files))

if __name__ == "__main__": main()
