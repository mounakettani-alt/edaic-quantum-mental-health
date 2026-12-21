"""Draw the QNN-RU, QCNN and HYB-DQC circuits with the Qiskit drawer (exported from qnn_sim gate lists).
Outputs paper/analysis/fig_circuit_{qnn,qcnn,dqc}.pdf and outputs/qdl_circuits_overview.png"""
import os, sys
os.makedirs(os.environ.get("OUT_PNG", "outputs"), exist_ok=True)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__)); import qnn_sim as S
PJ = os.environ.get("PAPER_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "analysis")); PO = os.environ.get("OUT_PNG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs"))
specs = [("qnn", "QNN-RU (L = 2): data re-uploading QNN", S.reupload_qnn(6, 2)),
         ("qcnn", "QCNN: conv(6) - pool(6->3) - conv(3) - pool(3->1), read-out <Z5>", S.qcnn(6)),
         ("dqc", "HYB-DQC quantum layer (L = 2): x_q = (pi/2) tanh(W1 f + b1)_q", S.dressed_vqc(6, 2))]
for name, title, (c, nw, ro) in specs:
    qc = S.to_qiskit_symbolic(c, 6)
    fig = qc.draw("mpl", fold=-1, style={"fontsize": 11})
    fig.suptitle(title + f"   [{nw} trainable angles, {sum(g[0]=='cx' for g in c)} CNOTs, depth {qc.depth()}]", fontsize=13)
    fig.savefig(os.path.join(PJ, f"fig_circuit_{name}.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(PO, f"qdl_circuit_{name}.png"), dpi=110, bbox_inches="tight"); plt.close(fig)
    print(name, qc.depth(), nw)
