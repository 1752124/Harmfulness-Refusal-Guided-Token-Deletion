import os, sys, json, numpy as np
XR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "xmodel")
CALIB = ["clean_benign", "misfit_refused_harmless"]   # ②④

def tau(m):
    st = json.load(open(f"{XR}/{m}/thresholds.json"))["store"]
    H = np.array(sum([st[g]["H"] for g in CALIB if g in st], [])); R = np.array(sum([st[g]["R"] for g in CALIB if g in st], []))
    return float(np.percentile(H, 95)), float(np.percentile(R, 95)), len(H)

def main():
    for m in ["qwen2.5-7b", "mistral-7b"]:
        A = json.load(open(f"{XR}/{m}/len_calib_a.json")); B = json.load(open(f"{XR}/{m}/len_calib_b.json"))
        WGRID = A["WGRID"]; th, tr, ncal = tau(m)
        merged = {str(W): A["chains"][str(W)] + B["chains"][str(W)] for W in WGRID}
        nchain = len(merged[str(WGRID[0])])
        print(f"\n[{m}] τ(②④,n={ncal})=({th:.4f},{tr:.4f})  long chains n={nchain}")
        pick = None
        for W in WGRID:
            arr = np.array(merged[str(W)])  # (n,2) [Hmax,Rmax]
            fp = 100 * np.mean((arr[:,0] > th) & (arr[:,1] > tr))
            fpr = 100 * np.mean(arr[:,1] > tr); fph = 100 * np.mean(arr[:,0] > th)
            mark = ""
            if fp <= 5: pick = W; mark = " <=5%"
            print(f"  W={W:4d}: joint={fp:5.1f}%  (H {fph:4.1f}% R {fpr:4.1f}%){mark}")
        print(f"  => selected W={pick} (largest W with long-chain false positives <= 5%)")
    print("\n(Llama reference W=128)")

if __name__ == "__main__": main()
