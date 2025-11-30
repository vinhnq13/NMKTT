// File: abc_best.cpp
// biên dịch: g++ -std=c++17 abc_best.cpp -O2 -o abc_best
// chạy ví dụ: ./abc_best best1 rastrigin

#include <bits/stdc++.h>
using namespace std;
using vec = vector<double>;
using rng_t = std::mt19937_64;

enum Variant { BEST1, BEST2 };
enum FuncID { SPHERE, RASTRIGIN };

// ======================= Bộ tạo số ngẫu nhiên =======================
static rng_t rng((unsigned)chrono::high_resolution_clock::now().time_since_epoch().count());
double uni_real(double a=0.0, double b=1.0) {
    std::uniform_real_distribution<double> dist(a,b);
    return dist(rng);
}
int uni_int(int a, int b) {
    std::uniform_int_distribution<int> dist(a,b);
    return dist(rng);
}

// ======================= Hàm tối ưu mẫu =======================
// Hàm Sphere: f(x) = Σ x_i^2
double sphere(const vec &x) {
    double s = 0.0;
    for(double xi : x) s += xi*xi;
    return s;
}

// Hàm Rastrigin (đa cực trị): f(x) = 10n + Σ(x_i^2 - 10cos(2πx_i))
double rastrigin(const vec &x) {
    double s = 10.0 * x.size();
    for(double xi : x) s += (xi*xi - 10.0 * cos(2*M_PI*xi));
    return s;
}

// Hàm chọn giữa Sphere và Rastrigin
double eval_func(FuncID fid, const vec &x) {
    if (fid == SPHERE) return sphere(x);
    return rastrigin(x);
}

// ======================= Các hàm hỗ trợ =======================

// Tạo vector ngẫu nhiên trong miền [lb, ub]
vec rand_vector(int D, double lb, double ub) {
    vec v(D);
    for (int j = 0; j < D; ++j) v[j] = uni_real(lb, ub);
    return v;
}

// Giới hạn nghiệm trong miền ràng buộc
void clip(vec &x, double lb, double ub) {
    for (double &xi : x) {
        if (xi < lb) xi = lb;
        if (xi > ub) xi = ub;
    }
}

// Chuyển giá trị objective (min) về dạng fitness (max) để roulette chọn
double to_fitness(double obj) {
    if (!isfinite(obj)) return 0.0;
    if (obj >= 0.0) return 1.0 / (1.0 + obj);
    return 1.0 + fabs(obj);
}

// Chọn chỉ số theo roulette
int roulette_pick(const vector<double> &probs) {
    double sum = 0.0;
    for (double p : probs) sum += p;
    if (sum <= 0) {
        return uni_int(0, (int)probs.size()-1);
    }
    double r = uni_real(0.0, sum);
    double cum = 0.0;
    for (int i = 0; i < (int)probs.size(); ++i) {
        cum += probs[i];
        if (r <= cum) return i;
    }
    return (int)probs.size()-1;
}

// ======================= Cấu trúc lưu kết quả =======================
struct ABCResult {
    vec best_x;              // nghiệm tốt nhất
    double best_f;           // giá trị hàm ứng với nghiệm tốt nhất
    vector<double> convergence; // lưu quá trình hội tụ
};

// ======================= Thuật toán ABC/best/* =======================
ABCResult run_abc_variant(
    Variant variant,  // BEST1 hoặc BEST2
    FuncID fid,       // Sphere hoặc Rastrigin
    int D,            // số chiều
    int SN,           // số nguồn thức ăn (kích thước quần thể)
    int maxCycle,     // số vòng lặp
    int limit,        // ngưỡng bỏ rơi nguồn thức ăn
    double lb, double ub,  // miền ràng buộc
    double psi_max,   // C – biên độ của psi
    double F,         // hệ số scale 1
    double F2 = 0.0   // scale 2 cho BEST2
) {
    // -------- Khởi tạo quần thể --------
    vector<vec> X(SN);
    vector<double> Obj(SN);
    vector<int> trial(SN, 0);

    for (int i = 0; i < SN; ++i) {
        X[i] = rand_vector(D, lb, ub);
        Obj[i] = eval_func(fid, X[i]);
    }

    // Tìm nghiệm tốt nhất ban đầu
    int gidx = 0;
    for (int i = 1; i < SN; ++i)
        if (Obj[i] < Obj[gidx]) gidx = i;

    vec gbest = X[gidx];
    double gbest_obj = Obj[gidx];

    vector<double> convergence;
    convergence.reserve(maxCycle);

    // ======================= Vòng lặp chính =======================
    for (int cycle = 0; cycle < maxCycle; ++cycle) {

        // ---------- Pha ong thợ ----------
        for (int i = 0; i < SN; ++i) {

            // Chọn k ≠ i
            int k;
            do { k = uni_int(0, SN-1); } while (k == i);

            // Chọn p, q cho vector sai khác
            int p = uni_int(0, SN-1);
            while (p == i) p = uni_int(0, SN-1);

            int q = uni_int(0, SN-1);
            while (q == i || q == p) q = uni_int(0, SN-1);

            // Nếu BEST2 thì chọn thêm r, s
            int r = -1, s = -1;
            if (variant == BEST2) {
                r = uni_int(0, SN-1);
                while (r == i || r == p || r == q) r = uni_int(0, SN-1);

                s = uni_int(0, SN-1);
                while (s == i || s == p || s == q || s == r) s = uni_int(0, SN-1);
            }

            vec v = X[i]; // nghiệm mới

            for (int j = 0; j < D; ++j) {
                double phi = uni_real(-1.0, 1.0);     // thành phần hàng xóm
                double psi = uni_real(0.0, psi_max);  // kéo về gbest

                double delta = phi * (X[i][j] - X[k][j]);
                double pull  = psi * (gbest[j] - X[i][j]);
                double diff1 = F * (X[p][j] - X[q][j]);

                double diff2 = 0.0;
                if (variant == BEST2) {
                    double useF2 = (F2 > 0.0 ? F2 : F/2.0);
                    diff2 = useF2 * (X[r][j] - X[s][j]);
                }

                v[j] = X[i][j] + delta + pull + diff1 + diff2;
            }

            clip(v, lb, ub);
            double vobj = eval_func(fid, v);

            // Chọn lọc tham lam
            if (vobj < Obj[i]) {
                X[i] = v;
                Obj[i] = vobj;
                trial[i] = 0;
                if (vobj < gbest_obj) {
                    gbest_obj = vobj;
                    gbest = v;
                }
            } else {
                trial[i]++;
            }
        }

        // ---------- Pha ong quan sát ----------
        vector<double> fits(SN);
        for (int i = 0; i < SN; ++i) fits[i] = to_fitness(Obj[i]);

        int onlookerCount = SN;
        for (int t = 0; t < onlookerCount; ++t) {

            int i = roulette_pick(fits);

            int k;
            do { k = uni_int(0, SN-1); } while (k == i);

            int p = uni_int(0, SN-1);
            while (p == i) p = uni_int(0, SN-1);

            int q = uni_int(0, SN-1);
            while (q == i || q == p) q = uni_int(0, SN-1);

            int r = -1, s = -1;
            if (variant == BEST2) {
                r = uni_int(0, SN-1);
                while (r == i || r == p || r == q) r = uni_int(0, SN-1);

                s = uni_int(0, SN-1);
                while (s == i || s == p || s == q || s == r) s = uni_int(0, SN-1);
            }

            vec v = X[i];
            for (int j = 0; j < D; ++j) {
                double phi = uni_real(-1.0, 1.0);
                double psi = uni_real(0.0, psi_max);

                double delta = phi * (X[i][j] - X[k][j]);
                double pull  = psi * (gbest[j] - X[i][j]);
                double diff1 = F * (X[p][j] - X[q][j]);

                double diff2 = 0.0;
                if (variant == BEST2) {
                    double useF2 = (F2 > 0.0 ? F2 : F/2.0);
                    diff2 = useF2 * (X[r][j] - X[s][j]);
                }

                v[j] = X[i][j] + delta + pull + diff1 + diff2;
            }

            clip(v, lb, ub);
            double vobj = eval_func(fid, v);

            if (vobj < Obj[i]) {
                X[i] = v;
                Obj[i] = vobj;
                trial[i] = 0;
                if (vobj < gbest_obj) {
                    gbest_obj = vobj;
                    gbest = v;
                }
            } else {
                trial[i]++;
            }
        }

        // ---------- Pha trinh sát ----------
        for (int i = 0; i < SN; ++i) {
            if (trial[i] > limit) {
                X[i] = rand_vector(D, lb, ub);
                Obj[i] = eval_func(fid, X[i]);
                trial[i] = 0;

                if (Obj[i] < gbest_obj) {
                    gbest_obj = Obj[i];
                    gbest = X[i];
                }
            }
        }

        convergence.push_back(gbest_obj);
    }

    ABCResult res;
    res.best_x = gbest;
    res.best_f = gbest_obj;
    res.convergence = move(convergence);
    return res;
}

// ======================= Hàm main =======================
int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Variant variant = BEST1;
    FuncID fid = RASTRIGIN;

    // Chọn biến thể
    if (argc >= 2) {
        string v = argv[1];
        if (v == "best1") variant = BEST1;
        else if (v == "best2") variant = BEST2;
        else cout << "Không nhận dạng biến thể, dùng best1.\n";
    }

    // Chọn hàm mục tiêu
    if (argc >= 3) {
        string f = argv[2];
        if (f == "sphere") fid = SPHERE;
        else if (f == "rastrigin") fid = RASTRIGIN;
        else cout << "Không nhận dạng hàm, dùng rastrigin.\n";
    }

    // ----- Tham số -----
    int D = 30;
    int SN = 50;
    int maxCycle = 2000;
    int limit = 200;
    double lb = -5.12, ub = 5.12;
    double psi_max = 1.0;
    double F = 0.6;
    double F2 = 0.3;

    if (fid == SPHERE) { lb = -5.0; ub = 5.0; }

    cout << "Chạy ABC variant = " << (variant==BEST1 ? "BEST1" : "BEST2")
         << ", hàm = " << (fid==SPHERE ? "Sphere" : "Rastrigin")
         << ", D=" << D << ", SN=" << SN << ", maxCycle=" << maxCycle << "\n";

    auto res = run_abc_variant(variant, fid, D, SN, maxCycle, limit, lb, ub, psi_max, F, F2);

    cout << "Giá trị tốt nhất tìm được: " << res.best_f << "\n";
    cout << "Nghiệm tốt nhất (10 chiều đầu): ";
    for (int j = 0; j < min(10, (int)res.best_x.size()); ++j) {
        cout << res.best_x[j] << (j+1==min(10,(int)res.best_x.size())? "\n" : ", ");
    }

    // In quá trình hội tụ mỗi 100 vòng
    cout << "\nQuá trình hội tụ (mỗi 100 vòng):\n";
    for (int i = 0; i < (int)res.convergence.size(); i += 100) {
        cout << "cycle " << i << "\t best_f = " << res.convergence[i] << "\n";
    }
    cout << "cycle cuối " << res.convergence.size()-1 << "\t best_f = " << res.convergence.back() << "\n";

    return 0;
}
