// UnbiasedStrata: the engine as a child process.
//
// The engines (`strata`, `strata-poly`) speak lines over stdin/stdout: `GEN <max_new> key=value... <id,id,...>` in,
// `T <id>` per token, `PP`, `RESUME`, `DONE ...`, `ERR ...` out, `STOP` to cancel, `QUIT` to end (docs/BACKENDS.md,
// "How a backend works"). This class owns one such child. It never blocks longer than the caller allows: the server
// loop polls it between tasks so a cancel from a disconnected client is seen within the poll interval.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace strata_frontend {

#ifndef _WIN32
// Reap a dead child: kill(pid, 0) would report a zombie as alive. The pid slot is shared with quit() on another
// thread (the supervisor polls this while a SIGTERM handler shuts down), so it is read once and cleared by
// compare-exchange. Nothing here or in quit() may pass a pid that is not > 0 to kill(): kill(-1, SIGKILL) kills every
// process the user owns (it took out two whole login sessions on 2026-10-17).
inline bool child_running(std::atomic<pid_t> & pid_slot, std::string & why) {
    pid_t pid = pid_slot.load();
    if (pid <= 0) {
        return false;
    }
    int status = 0;
    const pid_t result = ::waitpid(pid, &status, WNOHANG);
    if (result == 0 || (result < 0 && errno == EINTR)) {
        return true;
    }
    if (result < 0) {
        why = std::string("waitpid: ") + std::strerror(errno);
    } else if (WIFSIGNALED(status)) {
        why = "engine killed by signal " + std::to_string(WTERMSIG(status));
    } else if (WIFEXITED(status)) {
        why = "engine exited with code " + std::to_string(WEXITSTATUS(status));
    } else {
        why = "engine exited unexpectedly";
    }
    pid_slot.compare_exchange_strong(pid, -1);
    return false;
}
#endif

// One line from the engine, already classified.
struct EngineLine {
    enum Kind { NONE, TOKEN, BTOKEN, BADM, BDONE, PP, RESUME, REUSED, DONE, ERR, INFO, OTHER, EOF_ } kind = NONE;
    std::string raw;
    int32_t token = -1;
    int     slot  = -1;
    bool    badm_cont = false;
    // PP <done> <total> [<ms> <tok/s>]
    long long pp_done = 0, pp_total = 0;
    double    pp_ms = 0, pp_tps = 0;
    // RESUME <n> / REUSED <n>
    long long n = 0;
    // DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> [<drafts_accepted> <drafts_offered> <reused> ...]
    // BDONE <slot> <produced> <finish> <decode_ms> [read=...] [drafts=<offered>:<accepted>]
    long long produced = 0, prompt_n = 0, draft_accepted = 0, draft_offered = 0, reused = 0;
    double prompt_ms = 0, decode_ms = 0;
    std::string finish;   // stop | length | cancel | nonfinite
    std::string message;  // ERR text
};

class Engine {
public:
    Engine() = default;
    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;
    ~Engine() { quit(); }

#ifdef _WIN32
    bool start(const std::string & executable, const std::vector<std::string> & args, std::string & err) {
        SECURITY_ATTRIBUTES sa;
        sa.nLength = sizeof(SECURITY_ATTRIBUTES);
        sa.bInheritHandle = TRUE;
        sa.lpSecurityDescriptor = NULL;

        HANDLE child_in_rd = NULL;
        HANDLE child_in_wr = NULL;
        HANDLE child_out_rd = NULL;
        HANDLE child_out_wr = NULL;
        HANDLE child_err_rd = NULL;
        HANDLE child_err_wr = NULL;

        if (!CreatePipe(&child_in_rd, &child_in_wr, &sa, 0)) {
            err = "CreatePipe in failed: " + std::to_string(GetLastError());
            return false;
        }
        if (!SetHandleInformation(child_in_wr, HANDLE_FLAG_INHERIT, 0)) {
            err = "SetHandleInformation in failed";
            CloseHandle(child_in_rd); CloseHandle(child_in_wr);
            return false;
        }

        if (!CreatePipe(&child_out_rd, &child_out_wr, &sa, 0)) {
            err = "CreatePipe out failed: " + std::to_string(GetLastError());
            CloseHandle(child_in_rd); CloseHandle(child_in_wr);
            return false;
        }
        if (!SetHandleInformation(child_out_rd, HANDLE_FLAG_INHERIT, 0)) {
            err = "SetHandleInformation out failed";
            CloseHandle(child_in_rd); CloseHandle(child_in_wr);
            CloseHandle(child_out_rd); CloseHandle(child_out_wr);
            return false;
        }

        const char * verbose_env = std::getenv("UNBIASED_STRATA_VERBOSE_ENGINE");
        const bool filter_stderr = !(verbose_env && verbose_env[0] == '1' && verbose_env[1] == '\0');
        if (filter_stderr) {
            if (!CreatePipe(&child_err_rd, &child_err_wr, &sa, 0) ||
                !SetHandleInformation(child_err_rd, HANDLE_FLAG_INHERIT, 0)) {
                if (child_err_rd) CloseHandle(child_err_rd);
                if (child_err_wr) CloseHandle(child_err_wr);
                child_err_rd = NULL;
                child_err_wr = NULL;
            }
        }

        std::string cmdline = "\"" + executable + "\"";
        for (size_t i = 1; i < args.size(); ++i) {
            cmdline += " ";
            const std::string & a = args[i];
            if (a.find(' ') != std::string::npos || a.find('"') != std::string::npos || a.empty()) {
                cmdline += "\"";
                for (char c : a) {
                    if (c == '"') cmdline += "\\\"";
                    else cmdline += c;
                }
                cmdline += "\"";
            } else {
                cmdline += a;
            }
        }

        STARTUPINFOA si;
        ZeroMemory(&si, sizeof(si));
        si.cb = sizeof(si);
        si.hStdInput = child_in_rd;
        si.hStdOutput = child_out_wr;
        si.hStdError = child_err_wr ? child_err_wr : GetStdHandle(STD_ERROR_HANDLE);
        si.dwFlags |= STARTF_USESTDHANDLES;

        PROCESS_INFORMATION pi;
        ZeroMemory(&pi, sizeof(pi));

        std::vector<char> cmdline_buf(cmdline.begin(), cmdline.end());
        cmdline_buf.push_back('\0');

        BOOL success = CreateProcessA(
            executable.c_str(),
            cmdline_buf.data(),
            NULL,
            NULL,
            TRUE,
            0,
            NULL,
            NULL,
            &si,
            &pi
        );

        CloseHandle(child_in_rd);
        CloseHandle(child_out_wr);
        if (child_err_wr) CloseHandle(child_err_wr);

        if (!success) {
            err = "CreateProcess failed (" + std::to_string(GetLastError()) + "): " + executable;
            CloseHandle(child_in_wr);
            CloseHandle(child_out_rd);
            if (child_err_rd) CloseHandle(child_err_rd);
            return false;
        }

        CloseHandle(pi.hThread);
        hProcess_.store(pi.hProcess);
        pid_ = (int64_t) pi.dwProcessId;
        hInWr_ = child_in_wr;
        hOutRd_ = child_out_rd;
        hErrRd_ = child_err_rd;
        alive_ = true;
        if (hErrRd_ != NULL) {
            err_thread_ = std::thread(&Engine::pump_stderr_win, this);
        }
        return true;
    }
#else
    bool start(const std::string & executable, const std::vector<std::string> & args, std::string & err) {
        int to_child[2], from_child[2];
        if (::pipe(to_child) != 0 || ::pipe(from_child) != 0) {
            err = std::string("pipe: ") + std::strerror(errno);
            return false;
        }
        const pid_t pid = ::fork();
        if (pid < 0) {
            err = std::string("fork: ") + std::strerror(errno);
            return false;
        }
        if (pid == 0) {
            ::dup2(to_child[0], STDIN_FILENO);
            ::dup2(from_child[1], STDOUT_FILENO);
            ::close(to_child[0]); ::close(to_child[1]); ::close(from_child[0]); ::close(from_child[1]);
            std::vector<char *> argv;
            for (const std::string & a : args) {
                argv.push_back(const_cast<char *>(a.c_str()));
            }
            argv.push_back(nullptr);
            ::execv(executable.c_str(), argv.data());
            std::fprintf(stderr, "unbiased-strata: could not start the engine %s: %s\n", executable.c_str(), std::strerror(errno));
            ::_exit(127);
        }
        pid_ = pid;
        ::close(to_child[0]);
        ::close(from_child[1]);
        in_fd_  = to_child[1];
        out_fd_ = from_child[0];
        alive_  = true;
        return true;
    }
#endif

    // Reads start-up lines until READY.
    bool wait_ready(std::string & err, int timeout_s = 0) {
        const int64_t deadline = timeout_s > 0 ? now_ms() + (int64_t) timeout_s * 1000 : 0;
        std::string line;
        while (true) {
            int wait_ms = 1000;
            if (deadline) {
                const int64_t left = deadline - now_ms();
                if (left <= 0) {
                    err = "the engine did not become ready within " + std::to_string(timeout_s) + " s";
                    return false;
                }
                wait_ms = (int) std::min<int64_t>(left, 1000);
            }
            const int rc = read_line(line, wait_ms);
            if (rc < 0) {
                err = "the engine exited before it was ready (its messages are above)";
                return false;
            }
            if (rc == 0) {
                continue;
            }
            if (line.rfind("READY", 0) == 0) {
                char stop[16] = {0};
                long long ctx = 0;
                std::sscanf(line.c_str(), "READY %lld %15s", &ctx, stop);
                max_context_ = ctx;
                can_stop_    = std::strcmp(stop, "stop") == 0;
                ready_       = true;
                return true;
            }
            if (line.rfind("INFO ", 0) == 0) {
                parse_info(line.substr(5));
                continue;
            }
            if (line.rfind("ERR", 0) == 0) {
                err = line.size() > 4 ? line.substr(4) : "the engine reported an error";
                return false;
            }
            if (line.rfind("FATAL", 0) == 0) {
                err = line;
                return false;
            }
        }
    }

    // Writes one request line. `header` is `GEN <max_new> key=value...` or `GENI <max_new> key=value... <file>`.
    bool send_request(const std::string & header, const std::vector<int32_t> & ids) {
        std::string req = header;
        req.reserve(header.size() + ids.size() * 7 + 2);
        req += ' ';
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) {
                req += ',';
            }
            req += std::to_string(ids[i]);
        }
        req += '\n';
        busy_ = true;
        return send(req);
    }

    // Asks the engine to end the current control-channel request.
    bool stop() {
        return send("STOP\n");
    }

    // Asks the engine to end a decoding batch slot.
    bool bstop(int slot) {
        return send("BSTOP " + std::to_string(slot) + "\n");
    }

    // One classified line, waiting at most `timeout_ms`.
    bool next_line(EngineLine & out, int timeout_ms) {
        std::string line;
        const int rc = read_line(line, timeout_ms);
        if (rc == 0) {
            return false;
        }
        out = EngineLine{};
        out.raw = line;
        if (rc < 0) {
            out.kind = EngineLine::EOF_;
            return true;
        }
        classify(line, out);
        if (out.kind == EngineLine::DONE || out.kind == EngineLine::ERR) {
            busy_ = false;
        }
        return true;
    }

    // One command between requests.
    bool command(const std::string & line, const char * reply_prefix, std::string & reply, std::string & err, int timeout_ms = 5000) {
        if (!alive_) { err = "the engine is not running"; return false; }
        if (!send(line + "\n")) { err = "the engine is not running"; return false; }
        std::string got;
        const int64_t deadline = now_ms() + timeout_ms;
        while (true) {
            const int64_t left = deadline - now_ms();
            if (left <= 0) { err = "no reply from the engine"; return false; }
            const int rc = read_line(got, (int) left);
            if (rc < 0) { err = "the engine exited"; return false; }
            if (rc == 0) { continue; }
            if (got.rfind(reply_prefix, 0) == 0) { reply = got; return true; }
            if (got.rfind("ERR", 0) == 0) { err = got.size() > 4 ? got.substr(4) : "the engine reported an error"; return false; }
        }
    }

#ifdef _WIN32
    void quit() {
        HANDLE proc = hProcess_.exchange(NULL);
        if (proc != NULL) {
            send("QUIT\n");
            DWORD wait = WaitForSingleObject(proc, 3000);
            if (wait == WAIT_TIMEOUT) {
                TerminateProcess(proc, 1);
                WaitForSingleObject(proc, 1000);
            }
            CloseHandle(proc);
        }
        if (hInWr_ != NULL) { CloseHandle(hInWr_); hInWr_ = NULL; }
        if (hOutRd_ != NULL) { CloseHandle(hOutRd_); hOutRd_ = NULL; }
        if (err_thread_.joinable()) { err_thread_.join(); }
        if (hErrRd_ != NULL) { CloseHandle(hErrRd_); hErrRd_ = NULL; }
        alive_ = false;
    }

    bool reap_exit(std::string & why) {
        HANDLE proc = hProcess_.load();
        if (proc == NULL) {
            alive_ = false;
            return true;
        }
        DWORD res = WaitForSingleObject(proc, 0);
        if (res == WAIT_TIMEOUT) {
            return false;
        }
        DWORD exitCode = 0;
        GetExitCodeProcess(proc, &exitCode);
        why = "engine exited with code " + std::to_string(exitCode);
        alive_ = false;
        return true;
    }
#else
    void quit() {
        const pid_t pid = pid_.exchange(-1);
        if (pid > 0) {
            send("QUIT\n");
            int status = 0;
            pid_t reaped = 0;
            for (int i = 0; i < 100 && (reaped = ::waitpid(pid, &status, WNOHANG)) == 0; ++i) {
                ::usleep(100 * 1000);
            }
            if (reaped == 0) {
                ::kill(pid, SIGKILL);
                ::waitpid(pid, &status, 0);
            }
        }
        if (in_fd_  >= 0) { ::close(in_fd_);  in_fd_  = -1; }
        if (out_fd_ >= 0) { ::close(out_fd_); out_fd_ = -1; }
        alive_ = false;
    }

    bool reap_exit(std::string & why) {
        if (child_running(pid_, why)) {
            return false;
        }
        alive_ = false;
        return true;
    }
#endif

    bool alive() const { return alive_; }
    bool busy()  const { return busy_; }
    bool ready() const { return ready_; }
    bool can_stop() const { return can_stop_; }
    long long max_context() const { return max_context_; }
    int batch_slots() const {
        auto it = info_.find("batch_slots");
        return it == info_.end() ? 0 : std::max(0, std::atoi(it->second.c_str()));
    }
    const std::map<std::string, std::string> & info() const { return info_; }
    int64_t pid() const { return pid_; }

    static int64_t now_ms() {
#ifdef _WIN32
        return (int64_t) GetTickCount64();
#else
        struct timespec ts;
        ::clock_gettime(CLOCK_MONOTONIC, &ts);
        return (int64_t) ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
#endif
    }

private:
#ifdef _WIN32
    static bool suppress_stderr_line(const std::string & line) {
        if (line.rfind("native dense: blk.", 0) == 0 &&
            line.find("served as Q8_0 like its siblings") != std::string::npos) {
            return true;
        }
        if (line.rfind("strata verify: capturing the ", 0) == 0) {
            return true;
        }
        if (line.rfind("strata verify: captured the ", 0) == 0 &&
            line.find("upload no error, sync no error") != std::string::npos) {
            return true;
        }
        if (line.rfind("FileExpertSource: copied cache complement through layer ", 0) == 0) {
            return true;
        }
        return false;
    }

    void pump_stderr_win() {
        std::string pending;
        char chunk[4096];
        DWORD n = 0;
        while (ReadFile(hErrRd_, chunk, sizeof(chunk), &n, NULL) && n > 0) {
            pending.append(chunk, (size_t) n);
            size_t start = 0;
            while (true) {
                const size_t nl = pending.find('\n', start);
                if (nl == std::string::npos) break;
                std::string line = pending.substr(start, nl - start);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (!suppress_stderr_line(line)) {
                    line.push_back('\n');
                    std::fwrite(line.data(), 1, line.size(), stderr);
                    std::fflush(stderr);
                }
                start = nl + 1;
            }
            if (start > 0) pending.erase(0, start);
        }
        if (!pending.empty()) {
            if (pending.back() == '\r') pending.pop_back();
            if (!suppress_stderr_line(pending)) {
                pending.push_back('\n');
                std::fwrite(pending.data(), 1, pending.size(), stderr);
                std::fflush(stderr);
            }
        }
    }

    bool send(const std::string & s) {
        if (hInWr_ == NULL) {
            return false;
        }
        DWORD written = 0;
        size_t off = 0;
        while (off < s.size()) {
            BOOL ok = WriteFile(hInWr_, s.data() + off, (DWORD)(s.size() - off), &written, NULL);
            if (!ok || written == 0) {
                alive_ = false;
                return false;
            }
            off += (size_t) written;
        }
        return true;
    }

    int read_line(std::string & line, int timeout_ms) {
        const int64_t deadline = now_ms() + timeout_ms;
        while (true) {
            const size_t nl = buf_.find('\n');
            if (nl != std::string::npos) {
                line.assign(buf_, 0, nl);
                buf_.erase(0, nl + 1);
                while (!line.empty() && line.back() == '\r') {
                    line.pop_back();
                }
                return 1;
            }
            if (hOutRd_ == NULL) {
                return -1;
            }

            DWORD bytesAvail = 0;
            while (true) {
                if (!PeekNamedPipe(hOutRd_, NULL, 0, NULL, &bytesAvail, NULL)) {
                    if (!buf_.empty()) {
                        line.swap(buf_);
                        buf_.clear();
                        return 1;
                    }
                    alive_ = false;
                    return -1;
                }
                if (bytesAvail > 0) {
                    break;
                }
                if (timeout_ms <= 0) {
                    return 0;
                }
                if (now_ms() >= deadline) {
                    return 0;
                }
                Sleep(2);
            }

            char chunk[65536];
            DWORD to_read = (DWORD) std::min<size_t>(sizeof(chunk), (size_t) bytesAvail);
            DWORD bytesRead = 0;
            if (!ReadFile(hOutRd_, chunk, to_read, &bytesRead, NULL) || bytesRead == 0) {
                if (!buf_.empty()) {
                    line.swap(buf_);
                    buf_.clear();
                    return 1;
                }
                alive_ = false;
                return -1;
            }
            buf_.append(chunk, (size_t) bytesRead);
        }
    }
#else
    bool send(const std::string & s) {
        if (in_fd_ < 0) {
            return false;
        }
        size_t off = 0;
        while (off < s.size()) {
            const ssize_t n = ::write(in_fd_, s.data() + off, s.size() - off);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                alive_ = false;
                return false;
            }
            off += (size_t) n;
        }
        return true;
    }

    int read_line(std::string & line, int timeout_ms) {
        const int64_t deadline = now_ms() + timeout_ms;
        while (true) {
            const size_t nl = buf_.find('\n');
            if (nl != std::string::npos) {
                line.assign(buf_, 0, nl);
                buf_.erase(0, nl + 1);
                while (!line.empty() && line.back() == '\r') {
                    line.pop_back();
                }
                return 1;
            }
            if (out_fd_ < 0) {
                return -1;
            }
            int wait = timeout_ms <= 0 ? 0 : (int) std::max<int64_t>(0, deadline - now_ms());
            struct pollfd pfd = { out_fd_, POLLIN, 0 };
            const int pr = ::poll(&pfd, 1, wait);
            if (pr < 0) {
                if (errno == EINTR) {
                    continue;
                }
                alive_ = false;
                return -1;
            }
            if (pr == 0) {
                return 0;
            }
            char chunk[65536];
            const ssize_t n = ::read(out_fd_, chunk, sizeof chunk);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                if (!buf_.empty()) {
                    line.swap(buf_);
                    buf_.clear();
                    return 1;
                }
                alive_ = false;
                return -1;
            }
            buf_.append(chunk, (size_t) n);
        }
    }
#endif

    void parse_info(const std::string & kv) {
        size_t i = 0;
        while (i < kv.size()) {
            while (i < kv.size() && kv[i] == ' ') ++i;
            const size_t j = kv.find(' ', i);
            const std::string tok = kv.substr(i, j == std::string::npos ? std::string::npos : j - i);
            const size_t eq = tok.find('=');
            if (eq != std::string::npos) {
                info_[tok.substr(0, eq)] = tok.substr(eq + 1);
            }
            if (j == std::string::npos) break;
            i = j + 1;
        }
    }

    static void classify(const std::string & line, EngineLine & out) {
        if (line.size() > 2 && line[0] == 'T' && line[1] == ' ') {
            out.kind  = EngineLine::TOKEN;
            out.token = (int32_t) std::atoi(line.c_str() + 2);
        } else if (line.rfind("BT ", 0) == 0) {
            int s = -1, tok = -1;
            if (std::sscanf(line.c_str() + 3, "%d %d", &s, &tok) == 2) {
                out.kind  = EngineLine::BTOKEN;
                out.slot  = s;
                out.token = (int32_t) tok;
            } else {
                out.kind = EngineLine::OTHER;
            }
        } else if (line.rfind("BADM ", 0) == 0) {
            int s = -1, cont = 0;
            if (std::sscanf(line.c_str() + 5, "%d %d", &s, &cont) >= 2) {
                out.kind      = EngineLine::BADM;
                out.slot      = s;
                out.badm_cont = (cont != 0);
            } else {
                out.kind = EngineLine::OTHER;
            }
        } else if (line.rfind("BDONE ", 0) == 0) {
            char finish[32] = {0};
            int s = -1;
            const int got = std::sscanf(line.c_str() + 6, "%d %lld %31s %lf", &s, &out.produced, finish, &out.decode_ms);
            out.kind   = EngineLine::BDONE;
            out.slot   = s;
            out.finish = got >= 3 ? finish : "stop";
            const size_t dp = line.find("drafts=");
            if (dp != std::string::npos) {
                std::sscanf(line.c_str() + dp + 7, "%lld:%lld", &out.draft_offered, &out.draft_accepted);
            }
        } else if (line.rfind("DONE ", 0) == 0) {
            char finish[32] = {0};
            const int got = std::sscanf(line.c_str(), "DONE %lld %lld %lf %lf %31s %lld %lld %lld", &out.produced, &out.prompt_n,
                                        &out.prompt_ms, &out.decode_ms, finish, &out.draft_accepted, &out.draft_offered, &out.reused);
            out.kind   = EngineLine::DONE;
            out.finish = got >= 5 ? finish : "stop";
        } else if (line.rfind("PP ", 0) == 0) {
            out.kind = EngineLine::PP;
            std::sscanf(line.c_str(), "PP %lld %lld %lf %lf", &out.pp_done, &out.pp_total, &out.pp_ms, &out.pp_tps);
        } else if (line.rfind("RESUME ", 0) == 0) {
            out.kind = EngineLine::RESUME;
            out.n = std::atoll(line.c_str() + 7);
        } else if (line.rfind("REUSED ", 0) == 0) {
            out.kind = EngineLine::REUSED;
            out.n = std::atoll(line.c_str() + 7);
        } else if (line.rfind("ERR", 0) == 0) {
            out.kind    = EngineLine::ERR;
            out.message = line.size() > 4 ? line.substr(4) : "the engine reported an error";
        } else if (line.rfind("FATAL", 0) == 0) {
            out.kind    = EngineLine::ERR;
            out.message = line;
        } else if (line.rfind("INFO ", 0) == 0 || line.rfind("WARN ", 0) == 0) {
            out.kind = EngineLine::INFO;
        } else {
            out.kind = EngineLine::OTHER;
        }
    }

#ifdef _WIN32
    std::atomic<HANDLE> hProcess_{NULL};
    std::atomic<int64_t> pid_{0};
    HANDLE hInWr_   = NULL;
    HANDLE hOutRd_  = NULL;
    HANDLE hErrRd_  = NULL;
    std::thread err_thread_;
#else
    std::atomic<pid_t> pid_{-1};
    int in_fd_   = -1;
    int out_fd_  = -1;
#endif
    std::string buf_;
    std::atomic<bool> alive_{false};
    bool busy_      = false;
    bool ready_     = false;
    bool can_stop_  = false;
    long long max_context_ = 0;
    std::map<std::string, std::string> info_;
};

} // namespace strata_frontend
