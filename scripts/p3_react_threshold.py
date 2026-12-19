# p3_react_threshold.py
# [T3] "마네킹이 맞고 반응하기 시작했다"고 볼 기준(REACT)을 정하는 실험.
#   기준이 너무 낮으면 마네킹의 작은 흔들림도 반응으로 보고, 너무 높으면 반응을 놓친다.
#   여러 기준으로 T3 를 교차검증해서 고른다 (테스트 영상은 쓰지 않음).
#   사용: python scripts/p3_react_threshold.py
#   출력: results/react_threshold.json
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import tekken_contact as T
import p3_final_experiments as E

THRESHOLDS = (0.04, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.40)


def main():
    mp, _ = E.load_set(E.KP_MP); same = set(mp)
    paths = {}
    res = {}
    for thr in THRESHOLDS:
        T.REACT = thr
        yo, yo_y = E.load_set(E.KP_YOLO, names=same); ya, ya_y = E.load_set(E.KP_YOLO)
        r = {}
        for tag, clips, lab in (("83", yo, yo_y), ("90", ya, ya_y)):
            r[tag] = dict(fold=E.evaluate(clips, lab, T.feat_t3, "temp", "fold"),
                          char=E.evaluate(clips, lab, T.feat_t3, "temp", "char"),
                          reacted=sum(k.reacted for k in clips.values()))
        res[str(thr)] = r
        print(f"REACT={thr:.2f}  83개: 5겹 {r['83']['fold']['acc']:.3f} 캐릭터빼기 {r['83']['char']['acc']:.3f} (반응으로 찾음 {r['83']['reacted']})"
              f"  |  90개: 5겹 {r['90']['fold']['acc']:.3f} 캐릭터빼기 {r['90']['char']['acc']:.3f}", flush=True)
    json.dump(res, open(os.path.join(BASE, "results", "react_threshold.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
