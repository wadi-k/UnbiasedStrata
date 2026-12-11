// UnbiasedStrata: the server context with a Strata engine behind it. See strata_context.hpp.
//
// Where a function here mirrors one in llama.cpp's tools/server/server-context.cpp it says so; those are the places
// to look when the submodule pin moves.

#include "strata_context.hpp"
#include "engine.hpp"
#include "hy4_vocab.hpp"
#include "inkling.hpp"
#ifdef STRATA_INKLING_PACK
#include "inkling_vocab.hpp"
#endif
#include "literals.hpp"
#include "picture_cache.hpp"

#include "server-common.h"
#include "server-chat.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-schema.h"
#include "server-stream.h"

#include "build-info.h"
#include "chat.h"
#include "common.h"
#include "llama.h"
#include "log.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <set>
#include <chrono>
#include <thread>
#include <deque>
#include <map>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#endif

using strata_frontend::Engine;
using strata_frontend::EngineLine;

namespace {

// Hy4's template accepts three effort strings (Strata terminal/serve/hy4_dialect.py).
std::string hy4_effort(const std::string & effort) {
    if (effort == "none" || effort == "no_think" || effort == "off" || effort == "disabled" || effort == "false") return "no_think";
    if (effort == "max" || effort == "xhigh" || effort == "maximum") return "max";
    return "high";
}

// Qwen4's template strictly accepts ('xhigh', 'high', 'low', 'off') and raises on 'medium' or conflicting enable_thinking.
std::string qwen4_effort(const std::string & effort) {
    if (effort == "none" || effort == "off" || effort == "minimal" || effort == "disabled" || effort == "false") return "off";
    if (effort == "low") return "low";
    if (effort == "xhigh" || effort == "max" || effort == "maximum") return "xhigh";
    return "high";
}

// how long update_slots() waits for an engine line before returning to the queue (which then sees cancels)
constexpr int ENGINE_POLL_MS = 20;

// the engine keeps this many context slots back; a prompt plus max_new may not reach the context (UnbiasedStrata 1,
// REGINA-112: every request without max_tokens got a 500 until the front end counted it)
constexpr int ENGINE_CONTEXT_RESERVE = 8;

// mirrors server_slot in server-context.cpp, one per concurrent engine slot (1 in solo mode, up to batch_slots in --batch mode)
struct Slot {
    enum Mode { IDLE, SOLO, PROMOTING_TO_BATCH, ADMITTING, BATCH_DECODING };
    Mode mode = IDLE;
    int  engine_slot = 0;

    std::unique_ptr<server_task> task;

    bool started    = false; // GEN or BGEN written
    bool cancelled  = false; // the client went away: STOP/BSTOP sent, output is drained, no final result
    bool stop_sent  = false; // STOP or BSTOP sent for our own reason (stop string, limit); the final result is still sent
    bool is_promoted = false; // SOLO request promoted to BGEN mid-generation
    bool done_seen  = false; // ADMITTING: DONE arrived, waiting for BADM
    EngineLine done_line;
    long long sent_prompt_n = 0; // number of token IDs sent in the latest GEN/BGEN command

    std::vector<int32_t> prompt_ids;          // original prompt IDs (kept in SOLO for seamless batch promotion)
    llama_tokens         all_generated_tokens; // all generated token IDs (kept in SOLO for seamless batch promotion)

    std::string  generated_text;
    llama_tokens generated_tokens;
    size_t       n_sent_text = 0;

    server_slot_stats stats;
    stop_type   stop = STOP_TYPE_NONE;
    std::string stopping_word;
    bool        has_new_line = false;
    bool        truncated    = false;
    bool        has_next_token = true;

    int32_t n_predict = -1;

    std::string images_path; // the request's picture rows for GENI/BGENI (step 8); unlinked when the slot is released
    std::vector<uint64_t> image_keys; // one per picture, for img_keys= on the GENI line (0: none)

    // the live prefill line on the terminal (live_prefill_update): the last PP's position and engine time
    long long live_pp_done = 0;
    double    live_pp_ms   = 0;

    // the live decode line on the terminal (live_decode_update)
    std::chrono::steady_clock::time_point live_t0;     // the first generated token's arrival
    std::chrono::steady_clock::time_point live_t_mark; // the last update's time
    uint64_t live_n_mark    = 0;                       // n_gen at the last update
    bool     live_line_open = false;                   // a line is showing and has not been cleared

    bool active() const { return task != nullptr; }

    void release() {
        if (!images_path.empty()) {
#ifdef _WIN32
            _unlink(images_path.c_str());
#else
            ::unlink(images_path.c_str());
#endif
        }
        *this = Slot{};
    }

    bool has_budget() const {
        return n_predict < 0 || (int32_t) stats.n_gen < n_predict;
    }

    // mirrors server_slot::find_stopping_strings
    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) const {
        size_t stop_pos = std::string::npos;
        for (const std::string & word : task->params.antiprompt) {
            size_t pos;
            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;
                pos = text.find(word, from_pos);
            } else {
                pos = string_find_partial_stop(text, word);
            }
            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    const_cast<Slot *>(this)->stop          = STOP_TYPE_WORD;
                    const_cast<Slot *>(this)->stopping_word = word;
                    const_cast<Slot *>(this)->has_next_token = false;
                }
                stop_pos = pos;
            }
        }
        return stop_pos;
    }
};

// mirrors server_res_generator in server-context.cpp
struct res_generator : server_res_spipe {
    server_response_reader rd;
    res_generator(server_queue & queue_tasks, server_response & queue_results)
            : rd(queue_tasks, queue_results, /* polling_interval_seconds */ 1) {}
    void ok(const json & response_data) {
        status = 200;
        data   = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data   = safe_json_to_str({{ "error", error_data }});
    }
};

// mirrors ex_wrapper in server.cpp: a handler never throws; an exception becomes an error response
server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            error   = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            error   = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error   = ERROR_TYPE_SERVER;
            message = "unknown error";
        }
        auto res    = std::make_unique<server_http_res>();
        res->status = 500;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data   = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

std::string file_stem(const std::string & path) {
    const size_t slash = path.find_last_of("\\/");
    std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    const size_t dot = name.rfind(".gguf");
    if (dot != std::string::npos) {
        name.erase(dot);
    }
    return name;
}

} // namespace

struct strata_context_impl {
    common_params params;

    llama_model *       model = nullptr;
    const llama_vocab * vocab = nullptr;

    // images (PLAN.md step 8): the model's vision encoder and projector (--mmproj) run in this process on the CPU
    // through llama.cpp's mtmd, as upstream's strata-vision did in a child; the rows go to the engine in a file named
    // by a GENI request. Without --mmproj mctx stays null and image_url parts are refused by
    // oaicompat_chat_params_parse with llama.cpp's own message.
    mtmd_context *        mctx = nullptr;
    mtmd_helper_init_opt  init_opt{};
    int32_t               vision_width = 0;  // the projector's output width, checked against the model's embedding
    int32_t               image_pad_id = -1; // the token whose runs in the ids the engine replaces with picture rows
    bool                  p_mmproj_gpu = false;
    strata_frontend::PictureCache pictures; // encoded rows per picture (--picture-cache N; 64 pictures, 1 GiB)

    // --mmproj-swap: the encoder on the GPU only while pictures arrive. The first picture that is not in the picture
    // cache makes the engine give back swap_mib of its expert cache (CACHE <MiB>) and starts the worker
    // (vision_worker.cpp, the encoder with CUDA in its own process) in that VRAM; swap_idle_s after the last encoded
    // picture the worker is stopped and the cache takes the VRAM back (CACHE 0). mctx, the CPU encoder, still
    // prepares every picture (its id, rows and grid) and encodes it when the worker cannot.
    std::string              swap_worker;           // the worker's executable; empty: no swap
    std::string              swap_vocab;            // a GGUF whose vocabulary the worker's llama.cpp reads
    std::string              swap_mmproj;
    int                      swap_mib = 1280;
    int                      swap_idle_s = 120;
    int                      swap_max_tokens = 0, swap_min_tokens = 0; // what mctx was given: the same rows from both
    std::unique_ptr<Engine>  worker;                // queue thread only
    bool                     swap_refused = false;  // the engine cannot resize its cache: the CPU from now on
    std::atomic<bool>        swap_is_up{false};
    std::atomic<int64_t>     swap_last_ms{0};
    std::thread              swap_timer;
    mutable std::mutex                        raw_m; // the pictures as sent, by mtmd's id, until their rows are cached
    mutable std::map<std::string, raw_buffer> raw;
    mutable std::deque<std::string>           raw_order;

    // the texts of the vocabulary's control tokens and marker-like added tokens: inside a message they are text
    // (literals.hpp, USTRAT-14)
    strata_frontend::Literals literals;

    bool                         inkling_chat = false;
    bool                         qwen4_efforts = false;
    server_chat_params           chat_params;
    std::map<std::string, bool>  chat_caps;
    std::vector<llama_logit_bias> logit_bias_eog; // empty: the engine applies logit bias itself

    std::string model_name;
    std::string model_path;

    server_queue    queue_tasks;
    server_response queue_results;

    Engine                   engine;
    std::string              engine_exe;
    std::vector<std::string> engine_args;
    bool                     engine_is_poly = false;
    bool                     engine_is_hy4 = false;
    bool                     engine_is_ik2 = false;
    bool                     engine_is_inkling_metal = false;
    bool                     engine_is_inkling = false;
    bool                     engine_slot_read = false;

    long long                n_ctx = 0;
    int                      n_batch_slots = 0; // > 1 when the engine was started with --batch N
    std::atomic<bool>        stopping{false};
    std::atomic<bool>        engine_dead{false};

    std::vector<Slot>        slots{1}; // sized to std::max(1, n_batch_slots) once READY
    int                      ctl_slot = -1; // slot index currently owning GEN/BGEN control channel, or -1 if free

    int active_count() const {
        int n = 0;
        for (const auto & s : slots) if (s.active()) ++n;
        return n;
    }

    bool any_active() const {
        for (const auto & s : slots) if (s.active()) return true;
        return false;
    }

    int find_free_slot() const {
        for (size_t i = 0; i < slots.size(); ++i) {
            if (!slots[i].active()) return (int) i;
        }
        return -1;
    }

    int find_slot_by_task(int task_id) const {
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].active() && slots[i].task->id == task_id) return (int) i;
        }
        return -1;
    }

    void maybe_promote_solo() {
        if (n_batch_slots < 2 || ctl_slot < 0) return;
        Slot & s = slots[(size_t) ctl_slot];
        if (s.mode == Slot::SOLO && !s.cancelled && !s.stop_sent && s.stats.n_gen > 0 && s.images_path.empty() &&
            queue_tasks.queue_tasks_deferred_size() > 0 && find_free_slot() >= 0) {
            SRV_INF("task %d: promoting solo request to batch slot %d (queued=%zu)\n",
                    s.task->id, ctl_slot, queue_tasks.queue_tasks_deferred_size());
            s.mode = Slot::PROMOTING_TO_BATCH;
            engine.stop();
        }
    }

    void maybe_pop_deferred() {
        if (ctl_slot < 0 && find_free_slot() >= 0 && queue_tasks.queue_tasks_deferred_size() > 0) {
            queue_tasks.pop_deferred_task(-1);
        }
    }

    const char * engine_name() const {
        if (engine_is_hy4) return "strata-hy4";
        if (engine_is_inkling_metal || engine_is_inkling) return "strata-inkling";
        if (engine_is_ik2) return "strata-ik2";
        return engine_is_poly ? "strata-poly" : "strata";
    }

    // ---- queue callbacks -------------------------------------------------------------------------------------------

    void send_error(int id_task, const std::string & error, enum error_type type, int32_t n_prompt_tokens = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());
        auto res = std::make_unique<server_task_result_error>();
        res->id       = id_task;
        res->err_type = type;
        res->err_msg  = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = (int32_t) n_ctx;
        queue_results.send(std::move(res));
    }

    void send_error(const server_task & task, const std::string & error, enum error_type type) {
        send_error(task.id, error, type, task.n_tokens());
    }

    // mirrors process_single_task in server-context.cpp, for the task types this front end has
    bool process_new_task(server_task && task, bool is_yielding) {
        (void) is_yielding; // never yields: the engine is not driven from this process
        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION: {
                if (n_batch_slots < 2) {
                    if (slots[0].active()) {
                        queue_tasks.defer(std::move(task));
                        return true;
                    }
                    launch(0, std::move(task), /* use_batch */ false);
                    return true;
                }
                if (ctl_slot >= 0) {
                    queue_tasks.defer(std::move(task));
                    maybe_promote_solo();
                    return true;
                }
                const int idx = find_free_slot();
                if (idx < 0) {
                    queue_tasks.defer(std::move(task));
                    return true;
                }
                const bool use_batch = engine_slot_read || (active_count() > 0) || (queue_tasks.queue_tasks_deferred_size() > 0);
                launch(idx, std::move(task), use_batch);
                return true;
            }

            case SERVER_TASK_TYPE_CANCEL: {
                const int idx = find_slot_by_task(task.id_target);
                if (idx >= 0) {
                    cancel_slot(idx);
                }
                return true;
            }

            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                return true;

            case SERVER_TASK_TYPE_METRICS: {
                auto res = std::make_unique<server_task_result_metrics>();
                res->id = task.id;
                res->n_processing_slots = active_count();
                res->n_tasks_deferred   = (int) queue_tasks.queue_tasks_deferred_size();
                res->metrics            = metrics;
                queue_results.send(std::move(res));
                return true;
            }

            default:
                send_error(task, "this request type is not supported by this server", ERROR_TYPE_NOT_SUPPORTED);
                return true;
        }
    }

    // mirrors update_slots in server-context.cpp: called by the queue after each round of tasks
    void update_slots() {
        if (!any_active()) {
            if (worker && Engine::now_ms() - swap_last_ms.load() >= (int64_t) swap_idle_s * 1000) {
                swap_down("no picture for " + std::to_string(swap_idle_s) + " s");
            }
            maybe_pop_deferred();
            return;
        }
        maybe_promote_solo();
        maybe_pop_deferred();
        // keep the loop coming back while any request runs
        {
            server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
            task.id = queue_tasks.get_new_id();
            queue_tasks.post(std::move(task));
        }

        // read what the engine has, for a bounded time, so a cancel or new concurrent request posted meanwhile is seen within ENGINE_POLL_MS
        const int64_t until = Engine::now_ms() + ENGINE_POLL_MS;
        EngineLine line;
        while (any_active()) {
            const int left = (int) (until - Engine::now_ms());
            if (!engine.next_line(line, std::max(left, 0))) {
                break; // nothing more right now
            }
            handle_line(line);
            if (left <= 0) {
                break;
            }
        }
    }

    // ---- one request --------------------------------------------------------------------------------------------

    // mirrors launch_slot_with_task
    void launch(int idx, server_task && task, bool use_batch) {
        Slot & s = slots[(size_t) idx];
        s.release();
        s.task = std::make_unique<server_task>(std::move(task));
        s.engine_slot = idx;
        const server_task & t = *s.task;

        if (!engine.alive()) {
            send_error(t, "the engine is not running", ERROR_TYPE_UNAVAILABLE);
            s.release();
            return;
        }

        const int32_t n_prompt = t.n_tokens();
        if (n_prompt == 0) {
            send_error(t, "the prompt is empty", ERROR_TYPE_INVALID_REQUEST);
            s.release();
            return;
        }
        std::vector<int32_t> ids;
        if (t.tokens.has_mtmd) {
            std::string ierr;
            if (!encode_pictures(s, t, ids, ierr)) {
                send_error(t, ierr, ERROR_TYPE_SERVER);
                s.release();
                return;
            }
        } else {
            ids = t.tokens.get_text_tokens();
        }
        // Both Hy4 backends reserve one position in their native serve loop.
        const int reserve = engine_is_hy4 ? 1 : ENGINE_CONTEXT_RESERVE;
        const long long room = n_ctx - n_prompt - reserve;
        if (room <= 0) {
            send_error(t, string_format("the request exceeds the available context size: %d prompt tokens, context %lld (%d kept back)",
                                        n_prompt, n_ctx, reserve), ERROR_TYPE_EXCEED_CONTEXT_SIZE);
            s.release();
            return;
        }
        // n_predict: -1 and anything past the context become what is left, as llama-server does
        s.n_predict = t.params.n_predict;
        if (s.n_predict < 0 || s.n_predict > room) {
            if (s.n_predict > room) {
                SRV_WRN("n_predict %d exceeds the room left in the context, lowered to %lld\n", s.n_predict, room);
            }
            s.n_predict = (int32_t) room;
        }
        if (!t.params.sampling.grammar.grammar.empty()) {
            // the engine samples inside its own process and exposes no logits: a grammar (tools, json_schema,
            // tool_choice=required) cannot constrain it. Same as upstream PolyStrata. The parser still runs on the output.
            SRV_WRN("task %d: a grammar was requested (%zu chars); this engine does not constrain sampling, parsing only\n",
                    t.id, t.params.sampling.grammar.grammar.size());
        }

        if (!use_batch && n_batch_slots >= 2 && s.images_path.empty()) {
            s.prompt_ids = ids;
        }
        const std::string header = gen_header(t, s.n_predict, s.images_path, s.image_keys, use_batch ? idx : -1);
        if (!engine.send_request(header, ids)) {
            send_error(t, "the engine is not running", ERROR_TYPE_UNAVAILABLE);
            s.release();
            return;
        }
        s.started = true;
        s.mode = use_batch ? Slot::ADMITTING : Slot::SOLO;
        s.sent_prompt_n = (long long) ids.size();
        ctl_slot = idx;
        s.stats.update_prompt_start();
        SRV_INF("task %d (slot %d): %s prompt=%d n_predict=%d\n", t.id, idx, header.c_str(), n_prompt, s.n_predict);

        if (t.params.stream) {
            // the HTTP side sends the 200 and the stream headers on this, before the first token
            send_partial_response(s, completion_token_output{}, /* is_progress */ false, /* is_begin */ true);
        }
    }

    // `GEN <max_new> key=value...` or `BGEN <slot> <max_new> key=value...` from the request's sampling parameters.
    std::string gen_header(const server_task & t, int32_t max_new, const std::string & images_path = std::string(),
                           const std::vector<uint64_t> & image_keys = {}, int batch_slot = -1) const {
        const auto & s = t.params.sampling;
        std::string h;
        if (batch_slot >= 0) {
            h = (images_path.empty() ? "BGEN " : "BGENI ") + std::to_string(batch_slot) + " " + std::to_string(max_new);
            if (engine_slot_read && images_path.empty()) {
                h += " slot_read=1";
            }
        } else {
            h = (images_path.empty() ? "GEN " : "GENI ") + std::to_string(max_new);
        }
        char b[128];
        if (s.temp > 0.0f) {
            std::snprintf(b, sizeof b, " temperature=%g", (double) s.temp); h += b;
            if (s.top_p > 0.0f && s.top_p < 1.0f) { std::snprintf(b, sizeof b, " top_p=%g", (double) s.top_p); h += b; }
            // Hy4 supports the whole vocabulary. Inkling bounds sampling to its candidate buffer.
            int32_t top_k = std::max<int32_t>(0, s.top_k);
            if ((engine_is_inkling_metal || engine_is_inkling) && top_k == 0) top_k = 128;
            if ((engine_is_inkling_metal || engine_is_inkling) && top_k > 128) top_k = 128;
            if (!engine_is_hy4 && !engine_is_ik2 && !engine_is_inkling_metal && !engine_is_inkling) top_k = top_k == 0 ? 64 : std::min<int32_t>(top_k, 64);
            std::snprintf(b, sizeof b, " top_k=%d", top_k); h += b;
            if (s.min_p > 0.0f) { std::snprintf(b, sizeof b, " min_p=%g", (double) s.min_p); h += b; }
            if (s.seed != LLAMA_DEFAULT_SEED) { std::snprintf(b, sizeof b, " seed=%u", s.seed); h += b; }
        }
        const bool penalties = s.penalty_repeat != 1.0f || s.penalty_freq != 0.0f || s.penalty_present != 0.0f;
        if (penalties && s.penalty_last_n != 0) {
            std::snprintf(b, sizeof b, " penalty_last_n=%d penalty_repeat=%g penalty_freq=%g penalty_present=%g",
                          s.penalty_last_n < 0 ? (int) n_ctx : s.penalty_last_n,
                          (double) s.penalty_repeat, (double) s.penalty_freq, (double) s.penalty_present);
            h += b;
        }
        if (!s.logit_bias.empty() && !engine_is_poly && !engine_is_hy4 && !engine_is_inkling && !engine_is_inkling_metal) {
            std::string lb = " logit_bias=";
            for (size_t i = 0; i < s.logit_bias.size(); ++i) {
                if (i) lb += ',';
                std::snprintf(b, sizeof b, "%d:%g", s.logit_bias[i].token, (double) s.logit_bias[i].bias);
                lb += b;
            }
            h += lb;
        }
        if (!images_path.empty()) {
            // GENI <max_new> [key=value ...] image_pad=<id> <file> <ids>: the engine reads strata-vision records from the
            // file and places them at the runs of image_pad (src/poly/main.cpp take_pictures, generate.cpp for strata)
            // img_keys= (#2228): the conversation cache matches a picture by its key and grid, not its rows
            const std::string keys = strata_frontend::PictureCache::hex_list(image_keys);
            if (!keys.empty()) {
                h += " img_keys=" + keys;
            }
            h += " image_pad=" + std::to_string(image_pad_id) + " " + images_path;
        }
        return h;
    }

    // ---- pictures (step 8) ------------------------------------------------------------------------------------------

    // The projector file and the vision encoder, on the CPU: the GPU is the engine's. Fails when the projector's
    // output width is not the model's embedding width (the wrong mmproj for this model) or the vocabulary has no
    // <|image_pad|> token (a model family whose picture placeholders this front end does not know yet).
    bool init_vision(const common_params & p, std::string & err) {
        int32_t proj_width = 0;
        std::string projector_type;
        {
            gguf_init_params gp{ /* no_alloc */ true, /* ctx */ nullptr };
            gguf_context * gg = gguf_init_from_file(p.mmproj.path.c_str(), gp);
            if (gg == nullptr) {
                err = "cannot read the projector file " + p.mmproj.path;
                return false;
            }
            const int64_t k = gguf_find_key(gg, "clip.vision.projection_dim");
            if (k >= 0) {
                proj_width = (int32_t) gguf_get_val_u32(gg, k);
            }
            const int64_t type_key = gguf_find_key(gg, "clip.vision.projector_type");
            if (type_key >= 0 && gguf_get_kv_type(gg, type_key) == GGUF_TYPE_STRING) {
                projector_type = gguf_get_val_str(gg, type_key);
            }
            gguf_free(gg);
        }
        if (proj_width <= 0) {
            err = "the projector file has no clip.vision.projection_dim: " + p.mmproj.path;
            return false;
        }
        // the vocab-only model has no hparams; the embedding width comes from the GGUF's metadata
        char arch[64] = {0}, val[32] = {0};
        int32_t want = 0;
        if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch) > 0 &&
            llama_model_meta_val_str(model, (std::string(arch) + ".embedding_length").c_str(), val, sizeof val) > 0) {
            want = std::atoi(val);
        }
        if (want <= 0) {
            err = "cannot read the model's embedding width from " + p.model.path;
            return false;
        }
        if (proj_width != want) {
            err = string_format("the projector writes rows of %d values but the model's embedding width is %d: %s is not this model's mmproj",
                                proj_width, want, p.mmproj.path.c_str());
            return false;
        }
        const bool inkling = std::string_view(arch) == "inkling2" || std::string_view(arch) == "inkling2_loop";
        if (inkling != (projector_type == "inkling2v")) {
            err = "the vision projector type " + projector_type + " does not match the model architecture " + arch;
            return false;
        }
        const char * pad_text = inkling ? "<|unused_200054|>" : "<|image_pad|>";
        const llama_tokens pad = common_tokenize(vocab, pad_text, false, true);
        if (pad.size() != 1) {
            err = std::string("the model has no image placeholder token ") + pad_text;
            return false;
        }
        if (p.mmproj_use_gpu && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) == nullptr) {
            // ggml in this build has no GPU backend (the engines bring their own CUDA; llama.cpp's ggml is built
            // without it), so mtmd would silently run on the CPU
            err = "--mmproj-gpu: this build's ggml has no GPU backend; the encoder can only run on the CPU";
            return false;
        }
        // mtmd's default logger writes every level to stderr, its debug line add_text() among them: the whole
        // rendered prompt, once per request, into the journal (USTRAT-14). Through the common log instead, where
        // debug lines need the server's verbosity raised.
        mtmd_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_DEBUG && common_log_get_verbosity_thold() < LOG_DEFAULT_DEBUG) return;
            common_log_add(common_log_main(), level, "%s", text);
        }, nullptr);
        mtmd_context_params cp = mtmd_context_params_default();
        // the request parser (server-common) replaces each image_url part by a marker that is random per process
        // (get_media_marker); mtmd must look for that same marker, as server-context.cpp sets it
        cp.media_marker  = get_media_marker();
        cp.use_gpu       = p.mmproj_use_gpu; // CPU unless --mmproj-gpu (main.cpp): the card is the engine's
        cp.print_timings = false;
        cp.warmup        = p.mmproj_use_gpu; // on the card, allocate the work buffers now, not at the first picture
        cp.n_threads     = p.cpuparams.n_threads > 0 ? p.cpuparams.n_threads
                                                     : std::max(1u, std::thread::hardware_concurrency() / 2);
        // the picture's row budget: upstream's installer gave the CPU encoder 300 tokens and the GPU one 1024
        // (setup.py VISION); the encoder's attention is quadratic in it (a 1920x1080 screenshot uncapped is 2040
        // rows: 146 s on a Ryzen 7 1700). --image-max-tokens overrides.
        cp.image_max_tokens = p.image_max_tokens > 0 ? p.image_max_tokens : (p.mmproj_use_gpu ? 1024 : 300);
        if (p.image_min_tokens > 0) {
            cp.image_min_tokens = p.image_min_tokens;
        }
        mctx = mtmd_init_from_file(p.mmproj.path.c_str(), model, cp);
        if (mctx == nullptr || !mtmd_support_vision(mctx)) {
            if (mctx) { mtmd_free(mctx); mctx = nullptr; }
            err = "cannot load the vision encoder " + p.mmproj.path;
            return false;
        }
        vision_width = proj_width;
        image_pad_id = pad[0];
        p_mmproj_gpu = p.mmproj_use_gpu;
        swap_mmproj     = p.mmproj.path;
        swap_max_tokens = cp.image_max_tokens;
        swap_min_tokens = p.image_min_tokens > 0 ? p.image_min_tokens : 0;
        if (!swap_worker.empty()) {
            LOG_INF("vision swap: pictures are encoded on the GPU by %s, in %d MiB the expert cache gives up while they arrive "
                    "(given back after %d s without one)\n", swap_worker.c_str(), swap_mib, swap_idle_s);
        }
        LOG_INF("vision: %s, rows of %d, encoder on the %s (%d CPU threads), at most %d rows a picture, image_pad=%d\n",
                p.mmproj.path.c_str(), vision_width, cp.use_gpu ? "GPU" : "CPU", cp.n_threads, cp.image_max_tokens, image_pad_id);
        LOG_INF("vision: the rows of the last %zu pictures (%zu MiB at most) are kept for the turns that resend them\n",
                pictures.max_entries(), pictures.max_bytes() >> 20);
        return true;
    }

    // Encodes the request's pictures (the media chunks of its tokens) into one file of strata-vision records and
    // writes the ids the engine reads: the text tokens as they are, a run of image_pad per picture, one per row.
    bool encode_pictures(Slot & s, const server_task & t, std::vector<int32_t> & ids, std::string & err) {
        if (mctx == nullptr) {
            err = "images need the server started with --mmproj";
            return false;
        }
        std::FILE * f = open_pictures_file(s, err);
        if (f == nullptr) {
            return false;
        }
        const bool filled = fill_pictures(s, t, f, ids, err);
        const bool closed = std::fclose(f) == 0;
        if (!filled) {
            return false;
        }
        if (!closed) {
            err = "cannot write the pictures file";
            return false;
        }
        if (!ids.empty() && ids.back() == image_pad_id) {
            err = "a prompt cannot end in a picture";
            return false;
        }
        if (s.image_keys.empty() && !s.images_path.empty()) {
            // Text-only prompt on a vision-enabled server: drop the empty temp file so it uses GEN/BGEN
            // and supports seamless solo->batch promotion.
#ifdef _WIN32
            _unlink(s.images_path.c_str());
#else
            ::unlink(s.images_path.c_str());
#endif
            s.images_path.clear();
        }
        return true;
    }

    // the request's pictures file (s.images_path, unlinked when the slot is released)
    std::FILE * open_pictures_file(Slot & s, std::string & err) {
#ifdef _WIN32
        char temp_path[MAX_PATH];
        char temp_file[MAX_PATH];
        if (GetTempPathA(MAX_PATH, temp_path) == 0 ||
            GetTempFileNameA(temp_path, "ustr", 0, temp_file) == 0) {
            err = "cannot create the pictures file";
            return nullptr;
        }
        s.images_path = temp_file;
        std::FILE * f = std::fopen(temp_file, "wb");
        if (f == nullptr) {
            err = "cannot open the pictures file";
        }
        return f;
#else
        char name[] = "/tmp/unbiased-strata-pictures-XXXXXX";
        const int fd = ::mkstemp(name);
        if (fd < 0) {
            err = "cannot create the pictures file";
            return nullptr;
        }
        s.images_path = name;
        std::FILE * f = ::fdopen(fd, "wb");
        if (f == nullptr) {
            ::close(fd);
            err = "cannot open the pictures file";
        }
        return f;
#endif
    }

    // the ids with every picture's rows written to `f` and image_pad in their place; s.image_keys for the GENI line
    bool fill_pictures(Slot & s, const server_task & t, std::FILE * f, std::vector<int32_t> & ids, std::string & err) {
        const size_t n = t.tokens.size();
        ids.reserve(n);
        s.image_keys.clear();
        for (size_t i = 0; i < n;) {
            if (t.tokens[i] != LLAMA_TOKEN_NULL) {
                ids.push_back(t.tokens[i]);
                ++i;
                continue;
            }
            const mtmd_input_chunk * ch = image_chunk(t, i);
            if (ch == nullptr) {
                err = "only pictures are supported, not audio or video";
                return false;
            }
            const auto rows = picture_rows(ch, t.id, (int) s.image_keys.size() + 1, err);
            if (rows == nullptr) {
                return false;
            }
            if (!write_rows(f, *rows)) {
                err = "short write to the pictures file";
                return false;
            }
            ids.insert(ids.end(), (size_t) rows->n_tok, image_pad_id);
            s.image_keys.push_back(strata_frontend::PictureCache::engine_key(chunk_id(ch)));
            i += (size_t) rows->n_tok;
        }
        return true;
    }

    // the image chunk at position i of the task's tokens, nullptr for anything else
    static const mtmd_input_chunk * image_chunk(const server_task & t, size_t i) {
        const mtmd_input_chunk * ch = nullptr;
        try {
            ch = t.tokens.find_chunk(i).get();
        } catch (const std::exception &) {
            return nullptr;
        }
        if (ch == nullptr || mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            return nullptr;
        }
        return ch;
    }

    // mtmd names a bitmap by the SHA-256 of its bytes; the chunk carries it (empty for a placeholder)
    static std::string chunk_id(const mtmd_input_chunk * ch) {
        const char * id = mtmd_input_chunk_get_id(ch);
        return id == nullptr ? std::string() : std::string(id);
    }

    // one picture's rows: the cache's copy when the picture was seen before, else encoded now and remembered
    strata_frontend::PictureCache::Rows picture_rows(const mtmd_input_chunk * ch, int task_id, int index, std::string & err) {
        const std::string key = chunk_id(ch);
        if (auto hit = pictures.find(key)) {
            SRV_INF("task %d: picture %d: %d rows (%dx%d) from the cache\n", task_id, index, hit->n_tok, hit->nx, hit->ny);
            return hit;
        }
        const auto t0 = std::chrono::steady_clock::now();
        strata_frontend::PictureRows rows;
        bool swapped = false;
        if (!swap_worker.empty()) {
            std::string why;
            swapped = encode_rows_swap(ch, index, rows, why);
            if (!swapped) {
                SRV_WRN("task %d: picture %d: the GPU encoder did not run (%s); encoding on the CPU\n", task_id, index, why.c_str());
            }
        }
        if (!swapped && !encode_rows(ch, index, rows, err)) {
            return nullptr;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        SRV_INF("task %d: picture %d: %d rows (%dx%d) encoded in %.0f ms on the %s\n", task_id, index, rows.n_tok, rows.nx, rows.ny, ms,
                swapped ? "GPU (swap)" : p_mmproj_gpu ? "GPU" : "CPU");
        {
            std::lock_guard<std::mutex> lk(raw_m);
            raw.erase(key);
        }
        return pictures.put(key, std::move(rows));
    }

    // ---- --mmproj-swap ----------------------------------------------------------------------------------------------

    // The request's pictures as sent, kept by the id mtmd gave each chunk: the worker reads the file, not mctx's
    // prepared picture. `files` are the chunks' pictures in order (one chunk a picture; a tiled encoder is refused
    // later anyway).
    void remember_raw(const server_tokens & toks, const std::vector<raw_buffer> & files) const {
        if (swap_worker.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lk(raw_m);
        size_t k = 0;
        for (size_t i = 0; i < toks.size();) {
            if (toks[i] != LLAMA_TOKEN_NULL) {
                ++i;
                continue;
            }
            const mtmd_input_chunk * ch = toks.find_chunk(i).get();
            const std::string id = chunk_id(ch);
            if (k < files.size() && !id.empty() && raw.find(id) == raw.end()) {
                raw[id] = files[k];
                raw_order.push_back(id);
                while (raw_order.size() > 64) {
                    raw.erase(raw_order.front());
                    raw_order.pop_front();
                }
            }
            ++k;
            i += mtmd_input_chunk_get_n_tokens(ch);
        }
    }

    // The worker running in VRAM the engine gave back. Called between requests (launch), so the engine is idle.
    bool swap_up(std::string & err) {
        if (worker && worker->alive()) {
            return true;
        }
        if (worker) {
            swap_down("the GPU encoder exited");
        }
        if (swap_refused) {
            err = "the engine keeps its expert cache";
            return false;
        }
        const int64_t t0 = Engine::now_ms();
        std::string reply;
        if (!engine.command("CACHE " + std::to_string(swap_mib), "CACHE", reply, err, 120000)) {
            swap_refused = true; // (an engine without CACHE, or a cache that cannot change size)
            return false;
        }
        const int64_t t1 = Engine::now_ms();
        std::vector<std::string> args = {swap_worker, "--mmproj", swap_mmproj, "--model", swap_vocab, "--threads", "4"};
        if (swap_max_tokens > 0) { args.push_back("--image-max-tokens"); args.push_back(std::to_string(swap_max_tokens)); }
        if (swap_min_tokens > 0) { args.push_back("--image-min-tokens"); args.push_back(std::to_string(swap_min_tokens)); }
        worker = std::make_unique<Engine>();
        if (!worker->start(swap_worker, args, err) || !worker->wait_ready(err, 120)) {
            swap_down("the GPU encoder did not start");
            return false;
        }
        if (worker->max_context() != vision_width) {
            err = string_format("the GPU encoder's rows are %lld wide, not %d", worker->max_context(), vision_width);
            swap_down("the GPU encoder does not match");
            return false;
        }
        swap_is_up = true;
        swap_last_ms = Engine::now_ms();
        LOG_INF("vision swap: the expert cache gave %d MiB in %lld ms (%s); the GPU encoder started in %lld ms\n", swap_mib,
                (long long) (t1 - t0), reply.c_str(), (long long) (Engine::now_ms() - t1));
        return true;
    }

    // The worker stopped (its exit frees its VRAM) and the expert cache at its full size again. The engine must be
    // idle: between requests.
    void swap_down(const std::string & why) {
        if (worker) {
            worker->quit();
            worker.reset();
        }
        swap_is_up = false;
        std::string reply, err;
        if (!engine.alive() || engine.busy()) {
            return;
        }
        if (engine.command("CACHE 0", "CACHE", reply, err, 120000)) {
            LOG_INF("vision swap: %s: the GPU encoder stopped, the expert cache has its VRAM back (%s)\n", why.c_str(), reply.c_str());
        } else {
            SRV_WRN("vision swap: %s: the expert cache did not grow back: %s\n", why.c_str(), err.c_str());
        }
    }

    // one picture's rows from the worker; false (and `rows` untouched) when the CPU encoder has to do it
    bool encode_rows_swap(const mtmd_input_chunk * ch, int index, strata_frontend::PictureRows & rows, std::string & err) {
        raw_buffer bytes;
        {
            std::lock_guard<std::mutex> lk(raw_m);
            const auto it = raw.find(chunk_id(ch));
            if (it == raw.end()) {
                err = "the picture's file was not kept";
                return false;
            }
            bytes = it->second;
        }
        const int32_t n_tok = (int32_t) mtmd_input_chunk_get_n_tokens(ch);
        const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(ch);
        int32_t nx = 0, ny = 0;
        if (it == nullptr || n_tok < 1 || !picture_grid(it, n_tok, nx, ny)) {
            err = string_format("picture %d: %d rows are not a grid", index, n_tok);
            return false;
        }
        if (!swap_up(err)) {
            return false;
        }
#ifdef _WIN32
        char temp_path[MAX_PATH];
        char name[MAX_PATH];
        if (GetTempPathA(MAX_PATH, temp_path) == 0 ||
            GetTempFileNameA(temp_path, "upic", 0, name) == 0) {
            err = "cannot create the picture file";
            return false;
        }
        std::FILE * f = std::fopen(name, "wb");
        const bool wrote = f != nullptr && std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        if (f != nullptr) { std::fclose(f); }
#else
        char name[] = "/tmp/unbiased-strata-picture-XXXXXX";
        const int fd = ::mkstemp(name);
        if (fd < 0) {
            err = "cannot create the picture file";
            return false;
        }
        std::FILE * f = ::fdopen(fd, "wb");
        const bool wrote = f != nullptr && std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        if (f != nullptr) { std::fclose(f); } else { ::close(fd); }
#endif
        const std::string rows_name = std::string(name) + ".rows";
        std::string reply;
        bool ok = wrote && worker->command(std::string("ENC ") + name + " " + rows_name, "OK", reply, err, 120000);
#ifdef _WIN32
        _unlink(name);
#else
        ::unlink(name);
#endif
        if (!wrote) {
            err = "cannot write the picture file";
        }
        long n = 0;
        std::vector<float> embd;
        if (ok) {
            std::sscanf(reply.c_str(), "OK %ld", &n);
            if (n != n_tok) {
                err = string_format("the GPU encoder made %ld rows, the CPU one's plan is %d", n, n_tok);
                ok = false;
            }
        }
        if (ok) {
            embd.resize((size_t) n_tok * (size_t) vision_width);
            std::FILE * r = std::fopen(rows_name.c_str(), "rb");
            ok = r != nullptr && std::fread(embd.data(), sizeof(float), embd.size(), r) == embd.size();
            if (r != nullptr) { std::fclose(r); }
            if (!ok) {
                err = "cannot read the GPU encoder's rows";
            }
        }
#ifdef _WIN32
        _unlink(rows_name.c_str());
#else
        ::unlink(rows_name.c_str());
#endif
        swap_last_ms = Engine::now_ms();
        if (!ok) {
            return false;
        }
        rows.n_tok = n_tok;
        rows.nx    = nx;
        rows.ny    = ny;
        rows.width = vision_width;
        rows.embd  = std::move(embd);
        return true;
    }

    // the projector's output for one chunk
    bool encode_rows(const mtmd_input_chunk * ch, int index, strata_frontend::PictureRows & rows, std::string & err) {
        const int32_t n_tok = (int32_t) mtmd_input_chunk_get_n_tokens(ch);
        if (mtmd_encode_chunk(mctx, ch) != 0) {
            err = "the vision encoder failed";
            return false;
        }
        const float * embd = mtmd_get_output_embd(mctx);
        const mtmd_image_tokens * it = mtmd_input_chunk_get_tokens_image(ch);
        if (embd == nullptr || it == nullptr || n_tok < 1) {
            err = "the vision encoder returned nothing";
            return false;
        }
        if (!picture_grid(it, n_tok, rows.nx, rows.ny)) {
            err = string_format("picture %d: %d rows are not a grid (tiled encoders are not supported)", index, n_tok);
            return false;
        }
        rows.n_tok = n_tok;
        rows.width = vision_width;
        rows.embd.assign(embd, embd + (size_t) n_tok * (size_t) vision_width);
        return true;
    }

    // the grid from the decoder positions of the last row (strata-vision does the same)
    static bool picture_grid(const mtmd_image_tokens * it, int32_t n_tok, int32_t & nx, int32_t & ny) {
        const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) n_tok - 1);
        nx = (int32_t) last.x + 1;
        ny = (int32_t) last.y + 1;
        if (n_tok > 1 && nx == n_tok && ny == n_tok) {
            ny = 1;
        }
        return (int64_t) nx * ny == n_tok;
    }

    // one strata-vision record: the header, then the rows
    static bool write_rows(std::FILE * f, const strata_frontend::PictureRows & r) {
        const int32_t hdr[5] = {0x31455653, r.n_tok, r.nx, r.ny, r.width};
        if (std::fwrite(hdr, sizeof hdr, 1, f) != 1) {
            return false;
        }
        return std::fwrite(r.embd.data(), sizeof(float), r.embd.size(), f) == r.embd.size();
    }

    void cancel_slot(int idx) {
        if (idx < 0 || idx >= (int) slots.size()) return;
        Slot & s = slots[(size_t) idx];
        if (!s.active() || s.cancelled) {
            return;
        }
        SRV_INF("task %d (slot %d): cancelled by the client, stopping the engine's request\n", s.task->id, idx);
        s.cancelled = true;
        bool ok = true;
        if (s.mode == Slot::BATCH_DECODING) {
            ok = engine.bstop(s.engine_slot);
        } else if (ctl_slot == idx) {
            ok = engine.stop();
        }
        if (!ok) {
            // the engine is gone; the supervisor will report it
            if (ctl_slot == idx) ctl_slot = -1;
            s.release();
        }
    }

    void handle_line(const EngineLine & line) {
        switch (line.kind) {
            case EngineLine::TOKEN:
                if (ctl_slot >= 0) {
                    Slot & s = slots[(size_t) ctl_slot];
                    if (s.active() && !s.cancelled && s.has_next_token) {
                        on_token(s, line.token);
                    }
                }
                break;

            case EngineLine::BTOKEN:
                if (line.slot >= 0 && line.slot < (int) slots.size()) {
                    Slot & s = slots[(size_t) line.slot];
                    if (s.active() && !s.cancelled && s.has_next_token) {
                        on_token(s, line.token);
                    }
                }
                break;

            case EngineLine::RESUME:
                if (ctl_slot >= 0) {
                    Slot & s = slots[(size_t) ctl_slot];
                    if (s.active() && !s.is_promoted) {
                        s.stats.n_prompt_cached = (uint64_t) line.n;
                    }
                }
                break;

            case EngineLine::PP:
                if (ctl_slot >= 0) {
                    Slot & s = slots[(size_t) ctl_slot];
                    if (s.active() && !s.is_promoted) {
                        live_prefill_update(s, line);
                        if (!s.cancelled && s.task->params.stream && s.task->params.return_progress) {
                            send_partial_response(s, completion_token_output{}, /* is_progress */ true, false, line.pp_done);
                        }
                    }
                }
                break;

            case EngineLine::DONE:
                on_done(line);
                break;

            case EngineLine::BADM:
                on_badm(line);
                break;

            case EngineLine::BDONE:
                on_bdone(line);
                break;

            case EngineLine::ERR:
                if (ctl_slot >= 0) {
                    Slot & s = slots[(size_t) ctl_slot];
                    live_line_clear(s);
                    SRV_ERR("task %d (slot %d): engine: %s\n", s.task->id, ctl_slot, line.message.c_str());
                    if (!s.cancelled) {
                        send_error(*s.task, "engine: " + line.message, ERROR_TYPE_SERVER);
                    }
                    const int idx = ctl_slot;
                    ctl_slot = -1;
                    finish_slot(idx);
                } else {
                    SRV_ERR("engine error (no active ctl_slot): %s\n", line.message.c_str());
                }
                break;

            case EngineLine::EOF_:
                SRV_ERR("%s", "the engine closed its output during a request\n");
                for (size_t i = 0; i < slots.size(); ++i) {
                    Slot & s = slots[i];
                    if (!s.active()) continue;
                    live_line_clear(s);
                    if (!s.cancelled) {
                        send_error(*s.task, "the engine exited during the request", ERROR_TYPE_UNAVAILABLE);
                    }
                    s.release();
                }
                ctl_slot = -1;
                engine_dead = true;
                queue_tasks.terminate();
                break;

            case EngineLine::INFO:
                LOG_INF("engine: %s\n", line.raw.c_str());
                break;

            case EngineLine::REUSED:
            case EngineLine::OTHER:
            case EngineLine::NONE:
                break;
        }
    }

    bool accept_special_token(const Slot & s, llama_token token) const {
        return params.special ||
            s.task->params.sampling.preserved_tokens.find(token) != s.task->params.sampling.preserved_tokens.end();
    }

    // the live lines on the terminal are for a console only: a redirected stderr would collect every update
    static bool live_console() {
        static const bool console = [] {
#ifdef _WIN32
            return _isatty(_fileno(stderr)) != 0;
#else
            return ::isatty(fileno(stderr)) != 0;
#endif
        }();
        return console;
    }

    // A live prompt-reading speed on the terminal, rewritten in place at each of the engine's PP lines.
    void live_prefill_update(Slot & s, const EngineLine & l) {
        if (!s.active() || s.cancelled || !live_console() || active_count() > 1) {
            return;
        }
        const double    dms = l.pp_ms - s.live_pp_ms;
        const long long dn  = l.pp_done - s.live_pp_done;
        const double now_tps = s.live_pp_ms > 0.0 && dms > 0.0 && dn > 0 ? 1000.0 * (double) dn / dms : l.pp_tps;
        std::fprintf(stderr, "[prefill] %7lld /%7lld tok | now %6.1f tok/s | avg %6.1f tok/s    \r", l.pp_done, l.pp_total, now_tps, l.pp_tps);
        std::fflush(stderr);
        s.live_pp_done   = l.pp_done;
        s.live_pp_ms     = l.pp_ms;
        s.live_line_open = true;
    }

    // A live decode speed on the terminal: one line rewritten in place once a second while tokens arrive.
    void live_decode_update(Slot & s) {
        if (!live_console() || active_count() > 1) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (s.stats.n_gen == 1) {
            live_line_clear(s);   // the prefill line is wider than the decode line that replaces it
            s.live_t0 = s.live_t_mark = now;
            s.live_n_mark = 1;
            return;
        }
        const double since_mark = std::chrono::duration<double>(now - s.live_t_mark).count();
        if (since_mark < 1.0) {
            return;
        }
        const double since_start = std::chrono::duration<double>(now - s.live_t0).count();
        const uint64_t n_gen = (uint64_t) s.stats.n_gen;
        std::fprintf(stderr, "[decode] %7llu tok | now %6.1f tok/s | avg %6.1f tok/s    \r", (unsigned long long) n_gen,
                     (double) (n_gen - s.live_n_mark) / since_mark, (double) (n_gen - 1) / since_start);
        std::fflush(stderr);
        s.live_t_mark    = now;
        s.live_n_mark    = n_gen;
        s.live_line_open = true;
    }

    void live_line_clear(Slot & s) {
        if (s.live_line_open) {
            std::fprintf(stderr, "%-76s\r", "");
            std::fflush(stderr);
            s.live_line_open = false;
        }
    }

    // mirrors post_decode + process_token in server-context.cpp
    void on_token(Slot & s, llama_token tok) {
        if (s.stats.n_gen == 0) {
            s.stats.update_prompt_last();
        }
        s.stats.n_gen++;
        s.stats.update_gen_last();
        live_decode_update(s);

        if ((s.mode == Slot::SOLO || s.mode == Slot::PROMOTING_TO_BATCH) && n_batch_slots >= 2) {
            s.all_generated_tokens.push_back(tok);
        }

        completion_token_output result;
        result.tok          = tok;
        result.prob         = 1.0f;
        result.text_to_send = common_token_to_piece(vocab, tok, accept_special_token(s, tok));

        const std::string token_str = result.text_to_send;
        s.generated_text += token_str;
        if (s.task->params.return_tokens) {
            s.generated_tokens.push_back(tok);
        }
        s.has_next_token = true;

        const bool incomplete = validate_utf8(s.generated_text) < s.generated_text.size();

        if (!incomplete) {
            size_t pos = std::min(s.n_sent_text, s.generated_text.size());
            const std::string str_test = s.generated_text.substr(pos);
            bool send_text = true;

            size_t stop_pos = s.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                s.generated_text.erase(s.generated_text.begin() + pos + stop_pos, s.generated_text.end());
                pos = std::min(s.n_sent_text, s.generated_text.size());
            } else if (s.has_next_token && !llama_vocab_is_eog(vocab, tok)) {
                stop_pos  = s.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            if (send_text) {
                result.text_to_send = s.generated_text.substr(pos, std::string::npos);
                s.n_sent_text += result.text_to_send.size();
            } else {
                result.text_to_send = "";
            }
        } else {
            // A token can end mid-character. Its ID is ready even while its text is buffered.
            result.text_to_send.clear();
        }
        if (s.task->params.stream && (!incomplete || s.task->params.return_tokens)) {
            send_partial_response(s, result, false, false);
        }

        if (s.stats.n_gen > 0 && s.has_next_token && !s.has_budget()) {
            s.stop           = STOP_TYPE_LIMIT;
            s.has_next_token = false;
        }
        if (result.text_to_send.find('\n') != std::string::npos) {
            s.has_new_line = true;
        }
        if (llama_vocab_is_eog(vocab, tok)) {
            s.stop           = STOP_TYPE_EOS;
            s.has_next_token = false;
        }

        // a stop the engine does not know about (stop string, our limit): tell it, keep draining to its DONE/BDONE
        if (!s.has_next_token && s.stop != STOP_TYPE_EOS && !s.stop_sent) {
            if (s.mode == Slot::BATCH_DECODING) {
                s.stop_sent = true;
                engine.bstop(s.engine_slot);
            } else if (s.mode == Slot::SOLO || s.mode == Slot::PROMOTING_TO_BATCH) {
                s.stop_sent = true;
                engine.stop();
            }
            // In Slot::ADMITTING, wait for BADM and send BSTOP there if cont == 1.
        }
        // If a solo request just produced its first token while another request is queued, promote now.
        if (s.mode == Slot::SOLO && s.stats.n_gen == 1) {
            maybe_promote_solo();
        }
    }

    void finalize_done(int idx, const EngineLine & d) {
        Slot & s = slots[(size_t) idx];
        const server_task & t = *s.task;
        if (s.stats.t_prompt_last == 0) {
            s.stats.update_prompt_last();
        }
        if (s.stats.t_gen_last == 0 && s.stats.n_gen > 0) {
            s.stats.update_gen_last();
        }
        if (s.cancelled) {
            finish_slot(idx);
            return;
        }
        if (d.finish == "nonfinite") {
            send_error(t, "the engine produced non-finite logits", ERROR_TYPE_SERVER);
            finish_slot(idx);
            return;
        }
        if (s.stop == STOP_TYPE_NONE) {
            if (d.finish == "length") {
                s.stop      = STOP_TYPE_LIMIT;
                s.truncated = false;
            } else {
                s.stop = STOP_TYPE_EOS;
            }
        }
        send_final_response(s);
        finish_slot(idx);
    }

    void on_done(const EngineLine & d) {
        if (ctl_slot < 0) {
            return;
        }
        const int idx = ctl_slot;
        Slot & s = slots[(size_t) idx];
        if (!s.active()) {
            ctl_slot = -1;
            return;
        }
        const server_task & t = *s.task;
        live_line_clear(s);
        // the engine's own clock: prompt and decode times as it measured them
        SRV_INF("task %d (slot %d): DONE produced=%lld prompt=%lld prompt_ms=%.1f decode_ms=%.1f finish=%s drafts=%lld/%lld reused=%lld\n",
                t.id, idx, d.produced, d.prompt_n, d.prompt_ms, d.decode_ms, d.finish.c_str(), d.draft_accepted, d.draft_offered, d.reused);

        if (d.prompt_n != s.sent_prompt_n) {
            // the engine answered for another prompt: never pass that off as this request's reply
            SRV_ERR("task %d (slot %d): engine prompt size mismatch: sent %lld, engine reports %lld; refusing the response\n",
                    t.id, idx, s.sent_prompt_n, d.prompt_n);
            if (s.mode == Slot::ADMITTING) {
                s.done_seen = true;
                s.done_line = d;
                s.cancelled = true;
                send_error(t, "engine response prompt size mismatch", ERROR_TYPE_SERVER);
                return;
            }
            if (!s.cancelled) {
                send_error(t, "engine response prompt size mismatch", ERROR_TYPE_SERVER);
            }
            ctl_slot = -1;
            finish_slot(idx);
            return;
        }

        if (!s.is_promoted) {
            s.stats.n_prompt_cached    = (uint64_t) std::max<long long>(d.reused, (long long) s.stats.n_prompt_cached);
            s.stats.n_prompt_processed = (uint64_t) std::max<long long>(0, d.prompt_n - (long long) s.stats.n_prompt_cached);
        }
        s.stats.n_draft_tokens   += (uint64_t) d.draft_offered;
        s.stats.n_draft_accepted += (uint64_t) d.draft_accepted;

        if (s.mode == Slot::ADMITTING) {
            // BGEN always follows DONE with BADM <slot> <0|1>. Wait for BADM before freeing ctl_slot or finalizing.
            s.done_seen = true;
            s.done_line = d;
            return;
        }

        if (s.mode == Slot::PROMOTING_TO_BATCH) {
            const bool can_continue = !s.cancelled && !s.stop_sent && s.has_next_token && s.stop == STOP_TYPE_NONE &&
                                      s.has_budget() && d.finish == "cancel";
            if (can_continue) {
                const int32_t left = s.n_predict - (int32_t) s.stats.n_gen;
                if (left >= 1) {
                    std::vector<int32_t> combined = s.prompt_ids;
                    combined.insert(combined.end(), s.all_generated_tokens.begin(), s.all_generated_tokens.end());
                    const std::string header = gen_header(t, left, std::string(), {}, idx);
                    if (engine.send_request(header, combined)) {
                        s.mode          = Slot::ADMITTING;
                        s.is_promoted   = true;
                        s.done_seen     = false;
                        s.sent_prompt_n = (long long) combined.size();
                        SRV_INF("task %d (slot %d): promoted -> %s (total_ids=%zu, left=%d)\n",
                                t.id, idx, header.c_str(), combined.size(), left);
                        return;
                    }
                }
            }
            ctl_slot = -1;
            finalize_done(idx, d);
            return;
        }

        ctl_slot = -1;
        finalize_done(idx, d);
    }

    void on_badm(const EngineLine & b) {
        if (ctl_slot < 0 || b.slot != ctl_slot) {
            SRV_WRN("unexpected BADM slot=%d (ctl_slot=%d)\n", b.slot, ctl_slot);
            return;
        }
        const int idx = ctl_slot;
        ctl_slot = -1;
        Slot & s = slots[(size_t) idx];
        if (!s.active()) {
            maybe_pop_deferred();
            return;
        }
        SRV_INF("task %d (slot %d): BADM cont=%d\n", s.task->id, idx, b.badm_cont ? 1 : 0);
        if (b.badm_cont) {
            s.mode = Slot::BATCH_DECODING;
            if (s.cancelled || (!s.has_next_token && s.stop != STOP_TYPE_NONE)) {
                if (!s.stop_sent) {
                    s.stop_sent = true;
                    engine.bstop(idx);
                }
            }
            maybe_pop_deferred();
        } else {
            finalize_done(idx, s.done_line);
        }
    }

    void on_bdone(const EngineLine & d) {
        if (d.slot < 0 || d.slot >= (int) slots.size()) {
            return;
        }
        Slot & s = slots[(size_t) d.slot];
        if (!s.active()) {
            return;
        }
        const server_task & t = *s.task;
        live_line_clear(s);
        SRV_INF("task %d (slot %d): BDONE produced=%lld finish=%s decode_ms=%.1f drafts=%lld/%lld\n",
                t.id, d.slot, d.produced, d.finish.c_str(), d.decode_ms, d.draft_accepted, d.draft_offered);
        s.stats.n_draft_tokens   += (uint64_t) d.draft_offered;
        s.stats.n_draft_accepted += (uint64_t) d.draft_accepted;
        finalize_done(d.slot, d);
    }

    void finish_slot(int idx) {
        if (idx >= 0 && idx < (int) slots.size()) {
            slots[(size_t) idx].release();
        }
        maybe_pop_deferred();
    }

    // mirrors send_partial_response in server-context.cpp
    void send_partial_response(const Slot & s, const completion_token_output & tkn, bool is_progress, bool is_begin, long long pp_done = 0) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();
        const server_task & t = *s.task;

        res->id    = t.id;
        res->index = t.index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = t.n_tokens();
            res->progress.cache     = (int32_t) s.stats.n_prompt_cached;
            res->progress.processed = (int32_t) pp_done;
            res->progress.time_ms   = s.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = tkn.text_to_send;
            res->tokens  = { tkn.tok };
        }

        res->n_decoded             = (int32_t) s.stats.n_gen;
        res->n_prompt_tokens       = t.n_tokens();
        res->n_prompt_tokens_cache = (int32_t) s.stats.n_prompt_cached;
        res->post_sampling_probs   = t.params.post_sampling_probs;

        res->verbose           = t.params.verbose;
        res->res_type          = t.params.res_type;
        res->oaicompat_model   = t.params.oaicompat_model;
        res->oaicompat_cmpl_id = t.params.oaicompat_cmpl_id;

        if (s.stop != STOP_TYPE_NONE || t.params.timings_per_token) {
            res->stats = s.stats;
        }
        queue_results.send(std::move(res));
    }

    // mirrors send_final_response in server-context.cpp
    void send_final_response(Slot & s) {
        auto res = std::make_unique<server_task_result_cmpl_final>();
        server_task & t = *s.task;

        res->id      = t.id;
        res->id_slot = s.engine_slot;
        res->index   = t.index;

        if (t.params.stream) {
            res->content = "";
            res->tokens  = llama_tokens{};
        } else {
            res->content = std::move(s.generated_text);
            res->tokens  = std::move(s.generated_tokens);
        }
        res->stats           = s.stats;
        res->prompt          = tokens_to_str(vocab, t.tokens.get_text_tokens());
        res->response_fields = std::move(t.params.response_fields);

        res->truncated             = s.truncated;
        res->n_decoded             = (int32_t) s.stats.n_gen;
        res->n_prompt_tokens       = t.n_tokens();
        res->n_prompt_tokens_cache = (int32_t) s.stats.n_prompt_cached;
        res->n_tokens_cached       = t.n_tokens() + (int32_t) s.stats.n_gen;
        res->has_new_line          = s.has_new_line;
        res->stopping_word         = s.stopping_word;
        res->stop                  = s.stop;
        res->post_sampling_probs   = t.params.post_sampling_probs;

        res->verbose           = t.params.verbose;
        res->stream            = t.params.stream;
        // always report usage in the final streamed chunk: upstream PolyStrata's server does, and its clients
        // (tools/strata_bench.py reads prompt_tokens from it) do not send stream_options.include_usage
        res->include_usage     = true;
        res->res_type          = t.params.res_type;
        res->oaicompat_model   = t.params.oaicompat_model;
        res->oaicompat_cmpl_id = t.params.oaicompat_cmpl_id;

        res->generation_params = t.params;

        // cumulative server metrics
        metrics.add_prompt(s.stats.n_prompt_processed, (uint64_t) std::max<double>(0, s.stats.t_prompt_ms() * 1000));
        metrics.add_prompt_cached(s.stats.n_prompt_cached);
        metrics.predict.add(s.stats.n_gen, s.stats.n_gen_steps(), (uint64_t) s.stats.t_gen_us());
        metrics.n_draft_tokens   += s.stats.n_draft_tokens;
        metrics.n_draft_accepted += s.stats.n_draft_accepted;

        queue_results.send(std::move(res));
    }

    server_metrics metrics;

    // ---- routes ----------------------------------------------------------------------------------------------------

    std::unique_ptr<res_generator> create_response() {
        return std::make_unique<res_generator>(queue_tasks, queue_results);
    }

    json model_info_json() const {
        json modalities = json::array({"text"});
        if (chat_params.allow_image) {
            modalities.push_back("image");
        }
        return json {
            {"id",       model_name},
            {"object",   "model"},
            {"created",  std::time(0)},
            {"owned_by", "unbiasedstrata"},
            {"context_length",   n_ctx},
            {"input_modalities", modalities},
            {"meta", {
                {"vocab_type",  llama_vocab_type(vocab)},
                {"n_vocab",     llama_vocab_n_tokens(vocab)},
                {"n_ctx",       n_ctx},
                {"engine",      engine_name()},
            }},
        };
    }

    // ---- the literals of a request (literals.hpp) ----------------------------------------------------------------

    // the control tokens' texts and the marker-like added tokens' texts, from the vocabulary
    void init_literals() {
        std::vector<std::string> texts;
        const int32_t n = llama_vocab_n_tokens(vocab);
        for (int32_t id = 0; id < n; ++id) {
            const llama_token_attr attr = llama_vocab_get_attr(vocab, id);
            const char * text = llama_vocab_get_text(vocab, id);
            if (text == nullptr || *text == '\0') continue;
            if (attr & LLAMA_TOKEN_ATTR_CONTROL) {
                texts.emplace_back(text);
            } else if ((attr & LLAMA_TOKEN_ATTR_USER_DEFINED) && strata_frontend::Literals::marker_like(text)) {
                texts.emplace_back(text);
            }
        }
        literals = strata_frontend::Literals::from_texts(std::move(texts));
        LOG_INF("literals: %zu control-token texts are text inside a message%s\n", literals.tags.size(),
                literals.think_open.empty() ? "" : " (an assistant message keeps a leading <think> block)");
    }

    // the first UTF-8 character boundary at or after the middle of `s`; 0 when `s` is one character
    static size_t utf8_half(const std::string & s) {
        size_t cut = s.size() / 2;
        while (cut < s.size() && ((unsigned char) s[cut] & 0xC0) == 0x80) ++cut;
        return cut < s.size() ? cut : 0;
    }

    // Text inside a plain span, tokenized as text. parse_special=false keeps the control tokens as text; an added
    // token the tokenizer matches regardless (USER_DEFINED: <think>, <tool_call> in Qwen's vocabulary) is split in
    // two and each half tokenized again, until no piece is one. A one-character added token is that character.
    void tokenize_plain(const std::string & text, llama_tokens & out) const {
        for (llama_token t : common_tokenize(vocab, text, false, false)) {
            const llama_token_attr attr = llama_vocab_get_attr(vocab, t);
            if ((attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) == 0) {
                out.push_back(t);
                continue;
            }
            const std::string piece = common_token_to_piece(vocab, t, true);
            const size_t cut = utf8_half(piece);
            if (cut == 0) { // one character: that character
                out.push_back(t);
                continue;
            }
            tokenize_plain(piece.substr(0, cut), out);
            tokenize_plain(piece.substr(cut), out);
        }
    }

    // the rendered prompt tokenized: the plain spans (literals.hpp) as text, the rest with specials parsed and the
    // media markers resolved, as process_mtmd_prompt / tokenize_input_prompts do for a prompt without plain spans
    server_tokens tokenize_prompt(const std::string & prompt, const std::vector<std::pair<size_t, size_t>> & plain,
                                  const std::vector<raw_buffer> & files) const {
        server_tokens out(llama_tokens{}, mctx != nullptr);
        const bool add_bos = llama_vocab_get_add_bos(vocab);
        if (add_bos) {
            out.push_back(llama_vocab_bos(vocab));
        }
        const std::string marker = mctx != nullptr ? std::string(get_media_marker()) : std::string();
        size_t next_file = 0;
        auto special_segment = [&](const std::string & seg) {
            if (seg.empty()) return;
            size_t n_media = 0;
            if (!marker.empty()) {
                for (size_t p = seg.find(marker); p != std::string::npos; p = seg.find(marker, p + marker.size())) ++n_media;
            }
            if (n_media == 0) {
                for (llama_token t : common_tokenize(vocab, seg, false, true)) out.push_back(t);
                return;
            }
            if (next_file + n_media > files.size()) {
                throw std::invalid_argument("the prompt has more media markers than files");
            }
            const std::vector<raw_buffer> sub(files.begin() + (long) next_file, files.begin() + (long) (next_file + n_media));
            next_file += n_media;
            server_tokens part = process_mtmd_prompt(mctx, seg, sub, init_opt);
            remember_raw(part, sub);
            // mtmd adds the BOS this prompt already has
            size_t i = (add_bos && part.size() > 0 && part[0] == llama_vocab_bos(vocab)) ? 1 : 0;
            while (i < part.size()) {
                if (part[i] == LLAMA_TOKEN_NULL) {
                    const mtmd_input_chunk * chunk = part.find_chunk(i).get();
                    out.push_back(chunk);
                    i += mtmd_input_chunk_get_n_tokens(chunk);
                } else {
                    out.push_back(part[i]);
                    ++i;
                }
            }
        };
        size_t pos = 0;
        llama_tokens plain_toks;
        for (const auto & span : plain) {
            special_segment(prompt.substr(pos, span.first - pos));
            plain_toks.clear();
            tokenize_plain(prompt.substr(span.first, span.second - span.first), plain_toks);
            for (llama_token t : plain_toks) out.push_back(t);
            pos = span.second;
        }
        special_segment(prompt.substr(pos));
        if (next_file != files.size()) {
            throw std::invalid_argument("the prompt has fewer media markers than files");
        }
        return out;
    }

    // mirrors handle_completions_impl in server-context.cpp without the parts the engine has no use for
    // (n_cmpl > 1, prompt logging, message spans for checkpoints). `plain`: the prompt's byte spans that are text
    // (a control token's text inside a message, literals.hpp)
    std::unique_ptr<res_generator> handle_completions(const server_http_req & req, const json & data,
                                                      const std::vector<raw_buffer> & files, task_response_type res_type,
                                                      const std::vector<std::pair<size_t, size_t>> & plain = {}) {
        auto res = create_response();
        auto completion_id = gen_chatcmplid();
        auto & rd = res->rd;

        res->set_req(&req);

        int32_t sse_ping_interval = params.sse_ping_interval;

        try {
            const auto & prompt = data.at("prompt");

            std::vector<server_tokens> inputs;
            if (!plain.empty() && prompt.is_string()) {
                inputs.push_back(tokenize_prompt(prompt.get<std::string>(), plain, files));
            } else if (res_type != TASK_RESPONSE_TYPE_NONE && mctx != nullptr) {
                inputs.push_back(process_mtmd_prompt(mctx, prompt.get<std::string>(), files, init_opt));
                remember_raw(inputs.back(), files);
            } else {
                inputs = tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt);
            }
            if (inputs.size() != 1) {
                throw std::invalid_argument("this server takes one prompt per request");
            }

            server_task task = server_task(SERVER_TASK_TYPE_COMPLETION);
            task.id     = rd.get_new_id();
            task.tokens = std::move(inputs[0]);
            task.params = server_schema::eval_llama_cmpl_schema(vocab, params, logit_bias_eog, data);
            if (engine_is_hy4 && (!task.params.sampling.logit_bias.empty() || data.value("ignore_eos", false))) {
                throw std::invalid_argument("Hy4 does not implement logit_bias or ignore_eos");
            }
            if (engine_is_ik2 || engine_is_inkling_metal) {
                auto & s = task.params.sampling;
                if (!s.logit_bias.empty() || data.value("ignore_eos", false)) {
                    throw std::invalid_argument("Inkling does not implement logit_bias or ignore_eos");
                }
                if (engine_is_ik2 && s.penalty_last_n != 0 &&
                    (s.penalty_repeat != 1.0f || s.penalty_present != 0.0f || s.penalty_freq != 0.0f)) {
                    SRV_WRN("task %d: Inkling CUDA ignores unsupported penalties (repeat=%g present=%g freq=%g)\n",
                            task.id, (double) s.penalty_repeat, (double) s.penalty_present, (double) s.penalty_freq);
                    s.penalty_repeat  = 1.0f;
                    s.penalty_present = 0.0f;
                    s.penalty_freq    = 0.0f;
                    s.penalty_last_n  = 0;
                }
                const int limit = engine_is_ik2 ? 1000 : 128;
                if (s.top_k > limit) {
                    SRV_WRN("task %d: Inkling clamping top_k=%d to %d\n", task.id, s.top_k, limit);
                    s.top_k = limit;
                }
            }
            if (task.params.n_cmpl > 1) {
                throw std::invalid_argument("n > 1 is not supported by this server");
            }
            sse_ping_interval = task.params.sse_ping_interval;

            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = model_name;

            std::vector<server_task> tasks;
            tasks.push_back(std::move(task));
            rd.post_tasks(std::move(tasks));
        } catch (const std::exception & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        const auto should_stop = [this, &req] { return stopping.load() || req.should_stop(); };
        const bool stream = json_value(data, "stream", false);

        if (!stream) {
            auto all_results = rd.wait_for_all(should_stop);
            if (all_results.is_terminated) {
                return res; // connection closed
            } else if (all_results.error) {
                res->error(all_results.error->to_json());
                return res;
            } else {
                GGML_ASSERT(all_results.results.size() == 1);
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(all_results.results[0].get()) != nullptr);
                res->ok(all_results.results[0]->to_json());
            }
            return res;
        }

        // streaming: the first error is a plain (non-stream) error response, as OpenAI does
        auto first_result = rd.next(should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(should_stop());
            return res;
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // headers and status only
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status       = 200;
        res->content_type = "text/event-stream";
        res->set_next([this, res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({{"event", "error"}, {"data", res_json}});
                }
                return format_oai_sse(json {{ "error", res_json }});
            };
            auto effective_should_stop = [this, res_this]() { return stopping.load() || res_this->should_stop(); };

            try {
                if (effective_should_stop()) {
                    return false;
                }
                if (!res_this->data.empty()) {
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }
                server_response_reader & rd = res_this->rd;
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;
                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    return false;
                }
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true;
                    }
                    if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t) sse_ping_interval * 1000) {
                        timeout = true;
                        return true;
                    }
                    return false;
                });
                if (timeout) {
                    // a client with an idle timeout (pi: 5 minutes) stays attached; a client that is gone fails this write
                    output = ":\n\n";
                    return true;
                }
                if (result == nullptr) {
                    GGML_ASSERT(effective_should_stop());
                    return false;
                }
                if (result->is_error()) {
                    output = format_error(res_type, result->to_json());
                    return false;
                }
                GGML_ASSERT(
                    dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr ||
                    dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                );
                json res_json = result->to_json();
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    output = format_anthropic_sse(res_json);
                } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                    output = format_oai_resp_sse(res_json);
                } else {
                    output = format_oai_sse(res_json);
                }
                return true;
            } catch (const std::exception & e) {
                output = format_error(res_type, format_error_response(e.what(), ERROR_TYPE_SERVER));
                return false;
            }
        });
        return res;
    }
};

// ---- strata_context -------------------------------------------------------------------------------------------------

strata_context::strata_context() : impl(std::make_unique<strata_context_impl>()) {}
strata_context::~strata_context() = default;

bool strata_context::start_engine(const common_params & params, const std::string & engine_exe,
                                  const std::vector<std::string> & engine_args, std::string & err) {
    impl->params      = params;
    impl->engine_exe  = engine_exe;
    impl->engine_args = engine_args;
    impl->engine_is_poly = engine_exe.find("strata-poly") != std::string::npos;

    const std::filesystem::path checkpoint(params.model.path);
    const bool is_pack = checkpoint.extension() == ".strata";
#ifdef STRATA_INKLING_PACK
    if (is_pack && !identify_inkling_pack(checkpoint.string(), impl->engine_is_inkling_metal, err)) return false;
#endif
    impl->engine_is_hy4 = is_pack && !impl->engine_is_inkling_metal;
    std::vector<std::string> argv;
    argv.push_back(engine_exe);
    argv.push_back("--serve");
    if (is_pack) {
        // The child must execute the same pack whose vocabulary the front end reads.
        for (size_t i = 0; i < engine_args.size(); ++i) {
            if ((engine_args[i] == "--model" || engine_args[i] == "--native") &&
                (i + 1 == engine_args.size() || engine_args[i + 1] != checkpoint)) {
                err = "for .strata packs, -m selects the checkpoint for both the front end and the runner";
                return false;
            }
        }
    }
    if (impl->engine_is_inkling_metal) {
        argv.insert(argv.end(), {"--native", checkpoint.string()});
    }
    if (impl->engine_is_hy4) {
#ifndef STRATA_HY4_VOCAB
        err = "rebuild the front end with libzstd development files to read .strata checkpoints";
        return false;
#endif
        if (!params.mmproj.path.empty()) {
            err = "Hy4 text serving accepts a text checkpoint and its Engram shard";
            return false;
        }
        argv.insert(argv.end(), {"--model", checkpoint.string()});
        if (std::find(engine_args.begin(), engine_args.end(), "--engram") == engine_args.end()) {
            argv.insert(argv.end(), {"--engram", (checkpoint.parent_path() / "Hy4-Flash-Engram-Q8.strata").string()});
        }
    }
    for (const auto & a : engine_args) {
        argv.push_back(a);
    }
    return impl->engine.start(engine_exe, argv, err);
}

void strata_context::set_picture_cache(size_t entries, size_t bytes) {
    impl->pictures.configure(entries, bytes);
}

void strata_context::set_mmproj_swap(const std::string & worker_exe, const std::string & vocab_gguf, int mib, int idle_s) {
    impl->swap_worker = worker_exe;
    impl->swap_vocab  = vocab_gguf;
    impl->swap_mib    = mib;
    impl->swap_idle_s = idle_s;
}

bool strata_context::load(common_params & params, std::string & err) {
    auto & I = *impl;
    if (I.engine_is_hy4) {
        auto & defaults = params.default_template_kwargs;
        if (defaults.count("enable_thinking") && defaults.at("enable_thinking") == "false") {
            defaults["reasoning_effort"] = json("no_think").dump();
        } else if (defaults.count("reasoning_effort")) {
            auto effort = json::parse(defaults.at("reasoning_effort"));
            if (!effort.is_string()) {
                err = "Hy4 reasoning_effort must be a string";
                return false;
            }
            defaults["reasoning_effort"] = json(hy4_effort(effort.get<std::string>())).dump();
        }
    }
    I.params = params;

    // the vocabulary and the chat template, from the GGUF's metadata; no tensor is read
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
#ifdef STRATA_HY4_VOCAB
    if (I.engine_is_hy4) {
        I.model = load_hy4_vocab(params.model.path, mparams, err);

    } else
#endif
#ifdef STRATA_INKLING_PACK
    if (I.engine_is_inkling_metal) {
        I.model = load_inkling_vocab(params.model.path, mparams, err);
        if (!I.model) return false;
    } else
#endif
    {
        I.model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    }
    if (I.model == nullptr && !I.engine_is_hy4) {
        // An architecture this llama.cpp does not know (GLM 5.3 Flash's file says "glm5-next", from neurall's fork)
        // still has an ordinary vocabulary and chat template; the engine, not llama.cpp, runs the tensors. A
        // vocabulary-only load reads nothing architecture-specific, so the name is overridden to one llama.cpp knows.
        LOG_WRN("vocabulary load failed; retrying with general.architecture overridden to \"llama\" (vocabulary only)\n");
        llama_model_kv_override ov[3] = {};
        snprintf(ov[0].key, sizeof(ov[0].key), "%s", "general.architecture");
        ov[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        snprintf(ov[0].val_str, sizeof(ov[0].val_str), "%s", "llama");
        // Inkling 2 uses o200k's Unicode-mark-aware split and whole-piece BPE hits.
        // The pinned llama.cpp exposes this combination under its Granite embedding pre-tokenizer.
        gguf_context_ptr meta(gguf_init_from_file(params.model.path.c_str(), {true, nullptr}));
        auto meta_string = [&](const char * key) -> std::string {
            int64_t id = meta ? gguf_find_key(meta.get(), key) : -1;
            return id >= 0 && gguf_get_kv_type(meta.get(), id) == GGUF_TYPE_STRING
                ? gguf_get_val_str(meta.get(), id) : "";
        };
        if (meta_string("general.architecture") == "inkling2" || meta_string("general.architecture") == "inkling2_loop") {
            const std::string pre = meta_string("tokenizer.ggml.pre");
            if (pre == "inkling2" || pre == "inkling" || pre == "gpt-4o") {
                snprintf(ov[1].key, sizeof(ov[1].key), "%s", "tokenizer.ggml.pre");
                ov[1].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
                snprintf(ov[1].val_str, sizeof(ov[1].val_str), "%s", "granite-embed-multi-97m");
            }
        } else if (meta_string("tokenizer.ggml.pre") == "qwen4") {
            // Qwen4 uses the qwen35 pre-tokenizer split rule; override for pinned llama.cpp.
            snprintf(ov[1].key, sizeof(ov[1].key), "%s", "tokenizer.ggml.pre");
            ov[1].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
            snprintf(ov[1].val_str, sizeof(ov[1].val_str), "%s", "qwen35");
        }
        meta.reset();
        mparams.kv_overrides = ov;
        I.model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    }
    if (I.model == nullptr) {
        if (err.empty()) err = "could not read the vocabulary from " + params.model.path;
        return false;
    }
    I.vocab      = llama_model_get_vocab(I.model);
    I.init_literals();
    I.model_path = params.model.path;
    I.model_name = params.model_alias.empty() ? file_stem(params.model.path) : *params.model_alias.begin();

    if (!params.mmproj.path.empty()) {
        if (!I.init_vision(params, err)) {
            return false;
        }
    }

    // mirrors the chat template setup in server_context_impl::load_model
    {
        common_chat_templates_ptr chat_templates;
        bool enable_thinking = false;
        try {
            std::string chat_template = params.chat_template;
            const char * embedded = llama_model_chat_template(I.model, nullptr);
            const std::string_view source = chat_template.empty() && embedded
                ? std::string_view(embedded) : std::string_view(chat_template);
            I.inkling_chat = params.use_jinja && source.find("<|content_invoke_tool_json|>") != source.npos &&
                             source.find("<|content_thinking|>") != source.npos;
            I.qwen4_efforts = params.use_jinja && source.find("('xhigh', 'high', 'low', 'off')") != source.npos;
            if (I.inkling_chat) {
                if (chat_template.empty()) chat_template = embedded;
                // The pinned Jinja supports compact JSON separators. The template
                // already constructs the tool descriptor's fields in sorted order.
                string_replace_all(chat_template, "tojson(sort_keys=true, ", "tojson(");
                // Hand the opaque request marker through to mtmd so it consumes the
                // corresponding file; keep the image in its own Inkling message.
                string_replace_all(chat_template, "part.type in (\"image\",", "part.type in (\"media_marker\", \"image\",");
                string_replace_all(chat_template, "\"<|content_image|><|unused_200054|><|end_message|>\"",
                    "\"<|content_image|>\" ~ (part.text if part.type == 'media_marker' else '<|unused_200054|>') ~ \"<|end_message|>\"");
            }
            chat_templates = common_chat_templates_init(I.model, chat_template);
            LOG_INF("chat template, example_format: '%s'\n",
                    common_chat_format_example(chat_templates.get(), params.use_jinja, params.default_template_kwargs).c_str());
            const bool template_supports_thinking = params.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
            enable_thinking = params.enable_reasoning != 0 && template_supports_thinking;
            LOG_INF("chat template, thinking = %d\n", enable_thinking);
        } catch (const std::exception & e) {
            err = std::string("chat template parsing error: ") + e.what();
            return false;
        }
        I.chat_params = {
            /* use_jinja             */ params.use_jinja,
            /* prefill_assistant     */ params.prefill_assistant,
            /* reasoning_format      */ params.reasoning_format,
            /* chat_template_kwargs  */ params.default_template_kwargs,
            /* tmpls                 */ std::move(chat_templates),
            /* allow_image           */ I.mctx != nullptr,
            /* allow_audio           */ false,
            /* allow_video           */ false,
            /* enable_thinking       */ enable_thinking,
            /* reasoning_budget      */ -1, // needs a sampler the engine does not expose
            /* reasoning_budget_msg  */ std::string(),
            /* media_path            */ params.media_path,
            /* force_pure_content    */ params.force_pure_content_parser
        };
        I.chat_caps = common_chat_templates_get_caps(I.chat_params.tmpls.get());
    }

    // the engine: READY carries the context it allocated
    LOG_INF("waiting for the engine (%s) to load\n", I.engine_exe.c_str());
    std::string eerr;
    if (!I.engine.wait_ready(eerr, /* timeout_s */ 3600)) {
        err = "engine: " + eerr;
        return false;
    }
    const auto & info = I.engine.info();
    I.engine_is_inkling_metal = info.count("engine_kind") && info.at("engine_kind") == "inkling-metal";
    I.engine_is_inkling = info.count("engine") && info.at("engine").rfind("strata-inkling", 0) == 0;
    I.engine_slot_read = info.count("slot_read") && info.at("slot_read") == "1";
    I.engine_is_ik2 = info.count("engine_kind") && info.at("engine_kind") == "ik2";
    I.n_ctx = I.engine.max_context() > 0 ? I.engine.max_context() : params.n_ctx;
    if (I.n_ctx <= 0) {
        err = "the engine did not report its context size and -c was not given";
        return false;
    }
    I.n_batch_slots = I.engine.batch_slots();
    I.slots.clear();
    I.slots.resize((size_t) std::max(1, I.n_batch_slots));
    I.ctl_slot = -1;
    if (!I.engine.can_stop()) {
        LOG_WRN("%s", "the engine does not honour STOP: a cancelled request runs to its end\n");
    }
    for (const auto & kv : I.engine.info()) {
        LOG_INF("engine info: %s=%s\n", kv.first.c_str(), kv.second.c_str());
    }
    LOG_INF("engine ready: context %lld tokens, batch_slots %d, model %s\n", I.n_ctx, std::max(1, I.n_batch_slots), I.model_name.c_str());

    I.queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
        return impl->process_new_task(std::move(task), is_yielding);
    });
    I.queue_tasks.on_update_slots([this]() {
        impl->update_slots();
    });
    if (!I.swap_worker.empty() && I.mctx != nullptr) {
        // the queue runs update_slots only after a task: wake it while the GPU encoder is past its idle time
        I.swap_timer = std::thread([impl = impl.get()]() {
            while (!impl->stopping) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                if (impl->swap_is_up && Engine::now_ms() - impl->swap_last_ms.load() >= (int64_t) impl->swap_idle_s * 1000) {
                    server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                    task.id = impl->queue_tasks.get_new_id();
                    impl->queue_tasks.post(std::move(task));
                }
            }
        });
        I.swap_timer.detach(); // (it only sleeps and posts; terminate() sets `stopping`)
    }
    I.metrics.init();
    return true;
}

void strata_context::start_loop() {
    impl->queue_tasks.start_loop();
}

void strata_context::stop_loop() {
    impl->stopping.store(true);
    impl->queue_tasks.terminate();
}

void strata_context::terminate() {
    impl->stopping = true;
    if (impl->worker) {
        impl->worker->quit();
        impl->worker.reset();
    }
    impl->engine.quit();
    if (impl->mctx) {
        mtmd_free(impl->mctx);
        impl->mctx = nullptr;
    }
    if (impl->model) {
        llama_model_free(impl->model);
        impl->model = nullptr;
    }
}

bool strata_context::engine_exited(std::string & why) {
    if (impl->engine_dead) {
        why = "the engine closed its output";
        return true;
    }
    return impl->engine.reap_exit(why);
}

bool strata_context::engine_alive() const {
    return impl->engine.alive() && !impl->engine_dead;
}

long long strata_context::n_ctx() const {
    return impl->n_ctx;
}

void strata_context::init_routes(server_http_context & http) {
    strata_context_impl * I = impl.get();

    auto get_health = [I](const server_http_req &) {
        auto res = I->create_response();
        if (!I->engine.alive() || I->engine_dead) {
            res->error(format_error_response("the engine is not running", ERROR_TYPE_UNAVAILABLE));
            return res;
        }
        // llama.cpp's shape ("status") plus the fields upstream PolyStrata clients (tools/strata_bench.py,
        // its is_strata / wait_ready) look for: "service" and "loaded". The engine only serves once loaded.
        res->ok({{"status", "ok"}, {"busy", I->any_active()},
                 {"slots_total", std::max(1, I->n_batch_slots)}, {"slots_active", I->active_count()},
                 {"service", "strata"}, {"loaded", true},
                 {"model", I->model_name}, {"max_context", I->n_ctx}});
        return res;
    };

    auto get_models = [I](const server_http_req &) {
        auto res = I->create_response();
        res->ok(json {
            {"object", "list"},
            {"data", json::array({ I->model_info_json() })},
        });
        return res;
    };

    auto get_props = [I](const server_http_req &) {
        auto res = I->create_response();
        json caps = json::object();
        for (const auto & kv : I->chat_caps) {
            caps[kv.first] = kv.second;
        }
        if (I->qwen4_efforts) {
            caps["reasoning_effort_levels"] = json::array({"low", "high", "xhigh"});
        } else if (I->inkling_chat) {
            caps["reasoning_effort_levels"] = json::array({"minimal", "low", "medium", "high", "xhigh", "max"});
        } else if (I->engine_is_hy4) {
            caps["reasoning_effort_levels"] = json::array({"low", "medium", "high"});
        }
        const auto & sp = I->params.sampling;
        res->ok(json {
            {"default_generation_settings", {
                {"n_ctx", I->n_ctx},
                {"params", {
                    {"temperature",       sp.temp},
                    {"top_k",             sp.top_k},
                    {"top_p",             sp.top_p},
                    {"min_p",             sp.min_p},
                    {"repeat_penalty",    sp.penalty_repeat},
                    {"presence_penalty",  sp.penalty_present},
                    {"frequency_penalty", sp.penalty_freq},
                    {"repeat_last_n",     sp.penalty_last_n},
                    {"n_predict",         I->params.n_predict},
                }},
            }},
            {"total_slots", std::max(1, I->n_batch_slots)},
            {"model_path", I->model_path},
            {"model_alias", I->model_name},
            {"modalities", {{"vision", I->chat_params.allow_image}, {"audio", false}}},
            {"chat_template", common_chat_templates_source(I->chat_params.tmpls.get())},
            {"chat_template_caps", caps},
            {"build_info", std::string(llama_build_info())},
            {"engine", I->engine_name()},
        });
        return res;
    };

    // a control token's text inside a message stays text (literals.hpp): marked before the template renders,
    // unmarked after, and the spans it covered are tokenized as text
    auto parse_chat = [I](json & body, std::vector<raw_buffer> & files, std::vector<std::pair<size_t, size_t>> & plain) {
        if (I->engine_is_hy4) {
            auto kwargs = body.value("chat_template_kwargs", json::object());
            std::string effort = json_value(body, "reasoning_effort", json_value(kwargs, "reasoning_effort", std::string()));
            if (!kwargs.value("enable_thinking", true)) effort = "no_think";
            if (!effort.empty()) {
                body["reasoning_effort"] = hy4_effort(effort);
                body["chat_template_kwargs"]["enable_thinking"] = body["reasoning_effort"] != "no_think";
            }
        } else if (I->qwen4_efforts) {
            auto kwargs = body.value("chat_template_kwargs", json::object());
            std::string effort = json_value(body, "reasoning_effort", json_value(kwargs, "reasoning_effort", std::string()));
            if (effort.empty() && body.contains("reasoning") && body.at("reasoning").is_object()) {
                effort = json_value(body.at("reasoning"), "effort", std::string());
            }
            if (kwargs.contains("enable_thinking") && kwargs.at("enable_thinking").is_boolean() &&
                !kwargs.at("enable_thinking").get<bool>()) {
                effort = "off";
            }
            if (!effort.empty()) {
                const std::string mapped = qwen4_effort(effort);
                if (mapped == "off") {
                    body["reasoning_effort"] = "none";
                    body["chat_template_kwargs"]["enable_thinking"] = false;
                    if (body["chat_template_kwargs"].is_object()) {
                        body["chat_template_kwargs"].erase("reasoning_effort");
                    }
                } else {
                    body["reasoning_effort"] = mapped;
                    body["chat_template_kwargs"]["enable_thinking"] = true;
                    if (body["chat_template_kwargs"].is_object()) {
                        body["chat_template_kwargs"].erase("reasoning_effort");
                    }
                }
            }
        }
        bool marked = false;
        if (body.contains("messages")) {
            json * tools = body.contains("tools") ? &body.at("tools") : nullptr;
            marked = I->literals.mark_request(body.at("messages"), tools);
        }
        // The generic server translates effort "none" into enable_thinking=false.
        // Inkling's template reads the effort itself and renders it as level zero.
        const bool no_thinking = I->inkling_chat &&
            strata_frontend::prepare_inkling_chat(body, I->params.default_template_kwargs);
        json data = oaicompat_chat_params_parse(body, I->chat_params, files);
        if (I->qwen4_efforts && data.contains("prompt") && data.at("prompt").is_string()) {
            const std::string pr = data.at("prompt").get<std::string>();
            const size_t p0 = pr.find("Reasoning effort is set to ");
            std::string eff_line = p0 != std::string::npos ? pr.substr(p0, std::min<size_t>(40, pr.size() - p0)) : "<not found>";
            const size_t dot = eff_line.find('.');
            if (dot != std::string::npos) eff_line.resize(dot + 1);
            SRV_INF("qwen4 prompt: %s (req reasoning_effort=%s)\n", eff_line.c_str(),
                    body.contains("reasoning_effort") ? body.at("reasoning_effort").dump().c_str() : "<omitted>");
        }
        if (I->inkling_chat && !I->params.force_pure_content_parser) {
            auto tools = body.value("tools", json::array());
            if (body.value("tool_choice", json("auto")) == "none") tools.clear();
            auto format = body.contains("reasoning_format")
                ? common_reasoning_format_from_name(body.at("reasoning_format").get<std::string>())
                : I->chat_params.reasoning_format;
            strata_frontend::inkling_chat_parser(data, tools, format != COMMON_REASONING_FORMAT_NONE);
            // Open the text block for effort zero. With tools the first block may be a call.
            if (no_thinking && tools.empty() && data.value("generation_prompt", std::string()).empty() &&
                body.value("add_generation_prompt", true)) {
                const std::string prefix = "<|message_model|><|content_text|>";
                data["prompt"] = data.at("prompt").get<std::string>() + prefix;
                data["generation_prompt"] = prefix;
            }
        }
        if (marked) {
            std::string prompt = data.at("prompt").get<std::string>();
            plain = I->literals.unmark(prompt);
            data["prompt"] = std::move(prompt);
            SRV_INF("%zu control-token texts inside the messages are sent as text\n", plain.size());
        }
        return data;
    };

    auto post_chat_completions = [I, parse_chat](const server_http_req & req) {
        std::vector<raw_buffer> files;
        std::vector<std::pair<size_t, size_t>> plain;
        json body = json::parse(req.body);
        json body_parsed = parse_chat(body, files, plain);
        return I->handle_completions(req, body_parsed, files, TASK_RESPONSE_TYPE_OAI_CHAT, plain);
    };

    auto post_completions_oai = [I](const server_http_req & req) {
        std::vector<raw_buffer> files;
        const json body = json::parse(req.body);
        return I->handle_completions(req, body, files, TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    auto post_completions = [I](const server_http_req & req) {
        std::vector<raw_buffer> files;
        const json body = json::parse(req.body);
        return I->handle_completions(req, body, files, TASK_RESPONSE_TYPE_NONE);
    };

    auto post_apply_template = [I, parse_chat](const server_http_req & req) {
        auto res = I->create_response();
        std::vector<raw_buffer> files;
        std::vector<std::pair<size_t, size_t>> plain;
        json body = json::parse(req.body);
        json data = parse_chat(body, files, plain);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    auto post_tokenize = [I](const server_http_req & req) {
        auto res = I->create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special   = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces   = json_value(body, "with_pieces", false);
            llama_tokens tokens = tokenize_mixed(I->vocab, body.at("content"), add_special, parse_special);
            if (with_pieces) {
                for (const auto & token : tokens) {
                    std::string piece = common_token_to_piece(I->vocab, token);
                    json piece_json;
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }
                    tokens_response.push_back({{"id", token}, {"piece", piece_json}});
                }
            } else {
                tokens_response = tokens;
            }
        }
        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    auto post_detokenize = [I](const server_http_req & req) {
        auto res = I->create_response();
        const json body = json::parse(req.body);
        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(I->vocab, tokens);
        }
        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    auto post_anthropic_messages = [I, parse_chat](const server_http_req & req) {
        std::vector<raw_buffer> files;
        std::vector<std::pair<size_t, size_t>> plain;
        const json raw_body = json::parse(req.body);
        json body = server_chat_convert_anthropic_to_oai(raw_body);
        if (raw_body.contains("thinking") && raw_body.at("thinking").is_object()) {
            const std::string ttype = json_value(raw_body.at("thinking"), "type", std::string());
            if (ttype == "disabled") {
                body["reasoning_effort"] = "none";
            }
        }
        if (raw_body.contains("output_config") && raw_body.at("output_config").is_object()) {
            const std::string eff = json_value(raw_body.at("output_config"), "effort", std::string());
            if (!eff.empty()) {
                body["reasoning_effort"] = eff;
            }
        }
        json body_parsed = parse_chat(body, files, plain);
        return I->handle_completions(req, body_parsed, files, TASK_RESPONSE_TYPE_ANTHROPIC, plain);
    };

    auto post_anthropic_count_tokens = [I, parse_chat](const server_http_req & req) {
        auto res = I->create_response();
        std::vector<raw_buffer> files;
        std::vector<std::pair<size_t, size_t>> plain;
        const json raw_body = json::parse(req.body);
        json body = server_chat_convert_anthropic_to_oai(raw_body);
        json data = parse_chat(body, files, plain);
        const auto & prompt = data.at("prompt");
        size_t n_tok = 0;
        if (!plain.empty() && prompt.is_string()) {
            n_tok = I->tokenize_prompt(prompt.get<std::string>(), plain, files).size();
        } else if (I->mctx != nullptr && !files.empty()) {
            n_tok = process_mtmd_prompt(I->mctx, prompt.get<std::string>(), files, I->init_opt).size();
        } else {
            auto inputs = tokenize_input_prompts(I->vocab, I->mctx, prompt, true, true, I->init_opt);
            n_tok = inputs.empty() ? 0 : inputs[0].size();
        }
        res->ok(json{{"input_tokens", n_tok}});
        return res;
    };

    http.get ("/health",                    ex_wrapper(get_health));
    http.get ("/v1/health",                 ex_wrapper(get_health));
    http.get ("/props",                     ex_wrapper(get_props));
    http.get ("/models",                    ex_wrapper(get_models));
    http.get ("/v1/models",                 ex_wrapper(get_models));
    http.post("/completion",                ex_wrapper(post_completions));
    http.post("/completions",               ex_wrapper(post_completions));
    http.post("/v1/completions",            ex_wrapper(post_completions_oai));
    http.post("/chat/completions",          ex_wrapper(post_chat_completions));
    http.post("/v1/chat/completions",       ex_wrapper(post_chat_completions));
    http.post("/v1/messages",               ex_wrapper(post_anthropic_messages));
    http.post("/v1/messages/count_tokens",  ex_wrapper(post_anthropic_count_tokens));
    http.post("/tokenize",                  ex_wrapper(post_tokenize));
    http.post("/detokenize",                ex_wrapper(post_detokenize));
    http.post("/apply-template",            ex_wrapper(post_apply_template));
    http.get ("/v1/stream",                 ex_wrapper(server_stream_make_get_handler()));
    http.post("/v1/streams/lookup",         ex_wrapper(server_stream_make_lookup_handler()));
    http.del ("/v1/stream",                 ex_wrapper(server_stream_make_delete_handler()));
}
