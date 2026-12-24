# moveevidence-lab

Mô hình đồ chơi **chính xác tuyệt đối** (toàn bộ số là `fractions.Fraction`,
thư viện chuẩn thuần) của **thu thập bằng chứng cho phân bổ có ràng buộc**
và câu hỏi: *giảm bất định nói chung có đồng nghĩa phân giải được phân bổ
khả thi nào tốt hơn không — hay phải chấm bằng chứng theo bất định của
hiệu utility giữa các phân bổ khả thi?* Lấy cảm hứng từ abstract của
arXiv:2612.39396 — *Marginal Optimization Value of Evidence for Constrained
Allocation* (Hengguan Huang, Yixuan Zhang, Yang Song, Jingqi Sun, Samir
Bhatt, nộp 23/12/2026).

> Chỉ đọc abstract. Repo này **không** tái lập hệ thống/số liệu của tác giả
> (MOVE utility tổng cao hơn mọi baseline cùng ngân sách query trên 96
> instance giữ lại, 32 tập county, ba mục tiêu — là khẳng định của tác giả,
> chưa tái lập). Nó tự định nghĩa một mô hình nhỏ mà mọi đại lượng đều tính
> exact, để soi cơ chế khi nào bằng chứng đáng giá.

## Mô hình

- `n` món trọng số nguyên; **phân bổ khả thi** là tập con tổng trọng số
  không vượt `capacity` (ràng buộc knapsack).
- Utility chưa biết, prior là tập hữu hạn các **thế giới** (vector utility
  đầy đủ + xác suất hữu tỉ). Thế giới mã hoá được tương quan giữa các món;
  prior độc lập là trường hợp riêng.
- **Query** lộ đúng utility một món; posterior là các thế giới còn nhất
  quán, trọng số lại theo Bayes. Trạng thái niềm tin là bitmask trên thế
  giới.
- Sau tối đa `B` query thích ứng, chốt phân bổ khả thi có kỳ vọng utility
  hậu nghiệm cao nhất. Giá trị chính sách là kỳ vọng utility thật.
- Chính sách: **tối ưu DP exact** trên trạng thái niềm tin; **EVPI greedy**
  (query món có giá trị thông tin hoàn hảo một bước lớn nhất — bản exact
  của ý tưởng allocation-contrast, không làm mịn entropy, không model học);
  **variance greedy** (giảm bất định thuần); **entropy greedy** (Gini
  `1 − Σp²`, bản hữu tỉ exact thay entropy); **random**.

## Phát hiện (số exact, xem `benchmarks/bench.py`)

- **Món chắc thắng là bẫy variance**: món luôn chiếm một suất nhưng độ lớn
  100/200 có variance 2.500 và giá trị bằng chứng **đúng 0** — không kết
  quả query nào đổi phân bổ. Variance-greedy đốt query đầu vào đó (156,
  bằng không query), EVPI/tối ưu đạt 158 ngay ở B=1.
- **Census 1.296 instance** (n=4, capacity 2, prior hai điểm trên lưới):
  variance-greedy thua tối ưu ở B=1 trong **238/1.296 = 18,36%**, mất trung
  bình 0,2122 utility. Entropy-greedy thua **651/1.296 = 50,23%**, mất
  0,7168: mọi prior hai điểm p=1/2 có Gini bằng nhau 1/2 nên entropy mù
  hoàn toàn trước độ lớn quyết định. EVPI-greedy tối ưu theo cấu trúc ở
  B=1 (0 ca thua).
- **Giá trị bằng chứng chết ở hai cực ràng buộc**: capacity 0 hoặc đủ chứa
  tất cả thì gain của 1 query bằng 0; ở giữa (capacity 1–3 trên 4 món) gain
  hằng 2,5. Ràng buộc tạo ra giá trị của bằng chứng, không chỉ giới hạn nó.
- **Tương quan đổi giá trị query thứ hai, không đổi query đầu**: hai món
  tranh suất tương quan hoàn hảo so độc lập cùng biên — B=1 đều 7,5, nhưng
  B=2 tương quan vẫn 7,5 (một query giải quyết cả hai) còn độc lập lên
  8,75. Món **không phân bổ được** (trọng số vượt capacity) nhưng tín hiệu
  hoàn hảo cho món khác có EVPI bằng đúng món nó tín hiệu (2,5).
- **Lợi ích biên của ngân sách không đơn điệu giảm**: census 256 instance,
  **96/256** có gain biên tăng ở đâu đó (ví dụ gains 1,5 → 0,25 → 0,375 →
  0) — query bổ trợ nhau, nên "ngân sách càng nhiều càng ít giá trị biên"
  không phải định luật; dừng sớm theo gain biên quan sát được có thể cắt
  đúng trước bước nhảy.
- **Entropy thích nhiều kết quả hơn kết quả quyết định**: món ba kết quả
  4/5/6 (Gini 2/3, EVPI 1/3) được entropy chọn trước món 0/9 (Gini 1/2,
  EVPI 2); B=1 entropy đạt 5,333 so tối ưu 7.
- **Chi phí query**: dừng tối ưu exact — chi phí 0,1/query đã cắt kỳ vọng
  số query từ 2 xuống 1; chi phí ≥2 thì không query nữa (net 156). Ngân
  sách cố định B=2 của variance-greedy ở chi phí 5 còn net 148, thua cả
  không query.
- **Prior sai hại khâu chốt hơn khâu query**: prior tin món 0 là 0/20 đều
  1/2 trong khi thật 1/20, món 1 thật 9/10 đạt 10 — chốt theo prior tin
  cho giá trị thật **1** so oracle 9; một query theo prior sai đạt 6,7 so
  oracle 9,6 (vẫn dưới oracle không query); hai query mới hồi đủ 10,12.
  Bằng chứng không cứu được prior sai nếu ngân sách chỉ đủ sửa một nửa
  niềm tin.
- **Quy mô DP exact**: B=3, n=7 (128 thế giới, 64 phân bổ) 99 trạng thái
  DP ~1 giây; n=8 (256 thế giới) ~6,7 giây — exact khả thi cho instance
  nhỏ, và chính là mốc để chấm các xấp xỉ kiểu MOVE.

## Chạy

```bash
python3 -m unittest discover -s tests   # 10 test
python3 -m benchmarks.bench             # 9 bảng, ~9 giây
```

## English summary

Exact rational toy model of evidence acquisition for constrained
(knapsack) allocation, inspired by the abstract of arXiv:2612.39396
(MOVE). Finite world priors (correlation included), queries reveal one
item's utility, policies compared exactly: optimal belief-state DP,
one-step EVPI greedy (exact allocation contrast), variance greedy,
entropy (Gini) greedy, random. Findings: a sure-winner item with
variance 2500 has evidence value exactly 0 and traps variance-greedy;
over a 1296-instance census variance-greedy is suboptimal 18.36% and
entropy-greedy 50.23% at budget 1; evidence value vanishes at both
capacity extremes; correlation changes the second query's value, not
the first, and an unallocatable proxy can be worth as much as the item
it signals; marginal budget gains increase somewhere in 96/256
instances (queries can be complements); a miscalibrated prior hurts the
final commit (true value 1 vs oracle 9) more than query choice. The
authors' system and numbers are not reproduced; only the abstract was
read.

MIT License.
