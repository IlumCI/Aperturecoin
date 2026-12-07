// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software License, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <model/corpusstore.h>

#include <fs.h>
#include <util/strencodings.h>

#include <mutex>

namespace corpusstore {

namespace {

std::mutex g_mutex;
intmodel::Corpus g_corpus;
bool g_loaded = false;

} // namespace

bool Load(const std::vector<unsigned char>& encoding, const std::string& expected_root, std::string& error)
{
    intmodel::Corpus corpus;
    if (!intmodel::Corpus::Decode(encoding, corpus)) {
        error = "the corpus file is not a canonical corpus encoding";
        return false;
    }
    if (!expected_root.empty()) {
        const std::string root = HexStr(corpus.Commitment());
        if (root != expected_root) {
            error = "the corpus's root " + root + " does not match the chain's " + expected_root;
            return false;
        }
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    g_corpus = std::move(corpus);
    g_loaded = true;
    return true;
}

bool LoadFile(const std::string& path, const std::string& expected_root, std::string& error)
{
    std::vector<unsigned char> encoding;
    if (!fs::exists(path)) {
        error = "no corpus at " + path;
        return false;
    }
    fs::ifstream file(path, std::ios::binary);
    if (!file) {
        error = "cannot read the corpus at " + path;
        return false;
    }
    encoding.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    return Load(encoding, expected_root, error);
}

bool LoadBuiltIn(const std::string& expected_root, std::string& error)
{
    intmodel::Corpus corpus = intmodel::BuildTinyCorpus();
    if (!expected_root.empty()) {
        const std::string root = HexStr(corpus.Commitment());
        if (root != expected_root) {
            error = "the built-in corpus's root " + root + " does not match the chain's " + expected_root;
            return false;
        }
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    g_corpus = std::move(corpus);
    g_loaded = true;
    return true;
}

const intmodel::Corpus* Get()
{
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_loaded ? &g_corpus : nullptr;
}

std::string Root()
{
    const intmodel::Corpus* corpus = Get();
    if (!corpus) return {};
    return HexStr(corpus->Commitment());
}

std::vector<uint32_t> SequenceAt(uint64_t index)
{
    const intmodel::Corpus* corpus = Get();
    if (!corpus || index >= corpus->sequences.size()) return {};
    return corpus->sequences[index];
}

std::vector<std::vector<unsigned char>> ProofAt(uint64_t index)
{
    const intmodel::Corpus* corpus = Get();
    if (!corpus || index >= corpus->sequences.size()) return {};
    return corpus->Proof(index);
}

} // namespace corpusstore
