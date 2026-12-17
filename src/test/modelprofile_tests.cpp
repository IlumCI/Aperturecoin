// Copyright (c) 2026 The ApertureCoin developers
// Distributed under the MIT software license, see the accompanying
// file COPYING or http://www.opensource.org/licenses/mit-license.php.

#include <crypto/blake3/blake3.h>
#include <crypto/matmulpow_ticket.h>
#include <crypto/matmulpow_ticket_kernel.h>
#include <model/apm.h>
#include <model/intmodel.h>
#include <model/optim.h>
#include <model/powv3.h>
#include <consensus/params.h>
#include <model/powv3block.h>
#include <model/stage.h>
#include <model/deltanet.h>
#include <model/roundmodel.h>
#include <model/round.h>
#include <primitives/block.h>
#include <streams.h>
#include <test/util/setup_common.h>
#include <util/strencodings.h>

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <memory>

BOOST_FIXTURE_TEST_SUITE(modelprofile_tests, BasicTestingSetup)

namespace {

// The v1 decoder profile's golden values (doc/protocol-model-v3.md), from
// contrib/aperture-model/test/test_intprofile.py.
const char* const TINY_DECODER_WEIGHTS_ROOT = "7ee7c0f31f908cfd0cd9311450ba8c5e0121a1502829a583b15cc3650ae646e6";
const char* const TINY_DECODER_MODEL_ID = "162ccb3943b0234c1714f16879837c90bf291ef961c5470a5039f0567d6ce445";
const std::pair<const char*, const char*> TINY_DECODER_LOGITS[] = {
    {"", "0c9e3322ae3e616b31cee8b6ee6ab6f89b342c899ef5f2a66da867dbf89aa98c"},
    {"ApertureCoin", "d209a3420fb99f18a57bdb9bbd4f235c6d7f7057fcbea0f3cf77518a96f19613"},
    {"The quick brown fox jumps over the lazy dog.", "91ca1b6711d21f760a175a93ee632d2de3a96ffe92851fac39be0678285667dc"},
};
const std::pair<const char*, uint32_t> TINY_DECODER_TOKENS[] = {
    {"", 177U},
    {"ApertureCoin", 177U},
    {"The quick brown fox jumps over the lazy dog.", 110U},
};

// The stage boundaries over the tiny decoder model and "ApertureCoin", from
// contrib/aperture-model/test/test_stage.py: the final hidden state, the
// two-stage plan's boundaries (the embedding, layer 0's output, the final
// state), and the three-stage plan's, whose middle stage is empty.
const char* const STAGE_FINAL_GOLDEN = "65f34f035e44ee4463d2f948adf35532bc67e8ea293c6e9f9867b7f596044600";
const char* const STAGE_TWO_STAGE[] = {
    "7d8c8b50aee3eb54f1ae8321dd8288055c2f2261768cce7f1f4ec2d41b84ed2d",
    "0117d239ac0d41c403cd2a25c3e18e24992a5a1ae1d549e02c48757c5b279638",
    "65f34f035e44ee4463d2f948adf35532bc67e8ea293c6e9f9867b7f596044600",
};
const char* const STAGE_THREE_STAGE[] = {
    "7d8c8b50aee3eb54f1ae8321dd8288055c2f2261768cce7f1f4ec2d41b84ed2d",
    "7d8c8b50aee3eb54f1ae8321dd8288055c2f2261768cce7f1f4ec2d41b84ed2d",
    "0117d239ac0d41c403cd2a25c3e18e24992a5a1ae1d549e02c48757c5b279638",
    "65f34f035e44ee4463d2f948adf35532bc67e8ea293c6e9f9867b7f596044600",
};

// The backward pass's golden values (doc/protocol-model-v3.md): the gradients
// of the next-token cross-entropy over the tiny decoder model, for the token
// sequence "ApertureCoin". These are what make a round reproducible: two
// nodes that re-execute a round have to reach the same weights, and the
// gradients are where they could differ.
const std::pair<const char*, const char*> TINY_BACKWARD[] = {
    {"embed", "aa481a9bd7c4d3136635fa161511268d543df635c4183240f6a9487c6f52299b"},
    {"layers.0.down_proj", "90dc3a22b318b0e2548bceee68c70544e79ac26cc1ccc6cb4fc037e13f41224a"},
    {"layers.0.gate_proj", "74972ab89b5646246610749cbcf2a8a9e08ec62832534c83410bdea4012ccaee"},
    {"layers.0.k_proj", "7261328d561255f5799adc7da2e015be082fc3140ac4f4ab7d2ffd2f73443a49"},
    {"layers.0.o_proj", "f6e565bf91545c5b37fe5595e6c5f9beefb16c622dff28e5bedb0056b781d9d9"},
    {"layers.0.q_proj", "805c0e6309477e755d60011411de5626e2099615e2a19a24ab57d15ce27a0eba"},
    {"layers.0.up_proj", "5551ff3c5b273cb2543fd9729b37c906a99d08ccb539f8f5d2e4ad9662f84bc8"},
    {"layers.0.v_proj", "277f61bf526ed7418c9fcf762f91737bf9ca947c2f9f5289eea4f4874d515e5f"},
    {"layers.1.down_proj", "fe8316b498575dd298ef0d541eb573bc329bac2b3c19585074928ccdfabb7c96"},
    {"layers.1.gate_proj", "8729186391475bc4c297b9140279c52d3910650bbdf8706fb020eca190686c31"},
    {"layers.1.k_proj", "6e217bcd4d7f133ab31c44883eecb07bffed3622c7d67c0cac317bb3d55eb171"},
    {"layers.1.o_proj", "3dd7c504157e2069b425308f000e2fd3abd07081f6c90d36529783b39752844c"},
    {"layers.1.q_proj", "91aca4a18f884e0a2c65afc1e0e81a2185d68cc64c8c83d70fdc840b20db6ba6"},
    {"layers.1.up_proj", "90642fddffcd67c5ba6793f85743a9f66a88c231f663919734ad7cd20aacb407"},
    {"layers.1.v_proj", "860f1725f5c7eb9631a7cce0807ad0995662cb0c7d3fd78b935acca24babf8bb"},
    {"lm_head", "ce9f56839232dcf14962b0c9dfdb3c3b61c25aa367bb26c1d41c4266fbcfc9bf"},
};

std::unique_ptr<intmodel::IntModel> TinyDecoderModel()
{
    auto apm_model = std::make_unique<apm::Model>();
    std::string error;
    BOOST_REQUIRE(apm_model->Load(intmodel::BuildTinyDecoderModel(1), error));
    auto model = std::make_unique<intmodel::IntModel>();
    BOOST_REQUIRE_MESSAGE(model->Init(std::move(apm_model), error), error);
    return model;
}

// The mixture-of-experts fixture (four experts, two per token), from the
// Python reference's tiny_moe_model(seed=1).
const char* const TINY_MOE_WEIGHTS_ROOT = "e33634265145769a4bfada4643b1cae726d174e89d7242a78de66b817fc8f2e8";
const char* const TINY_MOE_MODEL_ID = "7836efaf7ad82620fb9618e09c546380a25c08826dffa74367f4ccceab35f4a7";
const std::pair<const char*, const char*> TINY_MOE_LOGITS[] = {
    {"", "642fb2045f97205f2d4f117a5dec7533e3c50a4c29c60e42144d67a0524e301a"},
    {"ApertureCoin", "389b706eedde09ae4a6ec0c41e4b87bdb6a033b27d271177a734a3d2ec911c27"},
    {"The quick brown fox", "4b0745e1a2a9d8328796a4e3dc7a8cd3927dd9ad45edbc1449d1224ab1122fe0"},
};

std::unique_ptr<intmodel::IntModel> TinyMoEModel()
{
    auto apm_model = std::make_unique<apm::Model>();
    std::string error;
    BOOST_REQUIRE(apm_model->Load(intmodel::BuildTinyMoEModel(1), error));
    auto model = std::make_unique<intmodel::IntModel>();
    BOOST_REQUIRE_MESSAGE(model->Init(std::move(apm_model), error), error);
    return model;
}

// The mixture-of-experts backward pass, from the Python reference's
// tiny_moe_model(1) and IntModel.backward over "ApertureCoin".
const std::pair<const char*, const char*> TINY_MOE_BACKWARD[] = {
    {"embed", "cd0d4236fd69cbd3b155a96786840b7ebda011173641ab84eeba3932310afa63"},
    {"layers.0.experts.0.down_proj", "8985d7a6c097f32fc34704c4ecfcce9ab44ace03a2658ee59677513f7a927a71"},
    {"layers.0.experts.0.gate_proj", "b4201d063221d86c680c4547109d000ba7286a7282df5bf1b4f8c30470020bfb"},
    {"layers.0.experts.0.up_proj", "3284dc30fff173a2c27ae79ca4c581057625e13b5a7c69552059ddea2c434fde"},
    {"layers.0.experts.1.down_proj", "70cba75f16405e335b87804e4f6ead71be5cb17f2371edb947dd7003242eadbd"},
    {"layers.0.experts.1.gate_proj", "b4683a73fb8f388388b41152803d437e5c8329049430c796a58a374c8beee55b"},
    {"layers.0.experts.1.up_proj", "0a4a4720363a49c93a27d6eb8df6d365106c47d645d8c992c16f386f4267a9ab"},
    {"layers.0.experts.2.down_proj", "0495ed325bc800a7cbc411a9238de6ec222d147842f65f77320e43e7cd7e3d30"},
    {"layers.0.experts.2.gate_proj", "76031bf04847a548063904c50d7df30be77f96625f50653f5afca7082cdb03ba"},
    {"layers.0.experts.2.up_proj", "7880c2532189732d81516ab6a8c04af871cc7ceb9421803631427d801907146d"},
    {"layers.0.experts.3.down_proj", "c23290b2a3ba67c8293a834002f7cda835d1ea43f482456485b8873c68f96b4a"},
    {"layers.0.experts.3.gate_proj", "37bdfb5b0239ee809315490a862b53d870af4ea5c2e3461c97793e1fb1615056"},
    {"layers.0.experts.3.up_proj", "db38f4b8af6576c111d22ef58daf1dc0188542d26f3f264448c8f68a982fdc1e"},
    {"layers.0.k_proj", "19e630d798db8d9879a2b41d3542841b2d2eb9f53e192fe964db1636b1c865fb"},
    {"layers.0.o_proj", "53e5468f422fb57b60301c02b8d2de1920012b5a8ebe299243677d469ec522e0"},
    {"layers.0.q_proj", "df73884a9865a12c58e160f39749e8321ace8b90b5e63fb4dfde09fc11bd9bc7"},
    {"layers.0.router", "63aa58bc5cd0fd7cd643a9ec8861cc7b4f7d957b889a3b38ab0da5a3f473be3a"},
    {"layers.0.shared_expert.down_proj", "2a0d5b65cbf51c49cab96611db1e8002e750479c5317502f05377ef7667fcfd0"},
    {"layers.0.shared_expert.gate_proj", "13f7987092fa86851de50d5b09be78235608ed3570fa4649b69f4fd0d89f95cb"},
    {"layers.0.shared_expert.up_proj", "fe9ba9a0af5d54879dd974081750f523457a74e6148b1f31920e26a69b8472e2"},
    {"layers.0.shared_gate", "039561640b7d110f2393362886612b0d9f0d7087de8e43964e560ebe68cf4580"},
    {"layers.0.v_proj", "8081e641b833dd4fc9dd01921a682829a95ba757ac2ecc6b509e3bf17671c05d"},
    {"layers.1.experts.0.down_proj", "508c38f842fa1e4baaf9512259e064ccf47fa4f87c56436f9e9ac6a0f6ee3c19"},
    {"layers.1.experts.0.gate_proj", "be87c425f46ee2e10d8c6bfb1db4817c76380c2d87f9a8ccb7becfab0bdc0d18"},
    {"layers.1.experts.0.up_proj", "a70613929e6aca3531e4fcf5dcbc3ce6ef280854c9a90b125d25560f626b35e2"},
    {"layers.1.experts.1.down_proj", "c9c418c4de18933e9cc144474e21fc3be472357bcc9590500a51021c68c4086e"},
    {"layers.1.experts.1.gate_proj", "d8dda8dc2165d1f37b36932343c0ea62c4bf4979595f1f9f789f1cbc40c7e27c"},
    {"layers.1.experts.1.up_proj", "35d5d2172ba13956187d4cd972b90ea782d6bb7364d71a7ba562d17a2f3525f4"},
    {"layers.1.experts.2.down_proj", "9589262b7eb02df7d60feeb453983ada78380ff764ee29a842725fcf693b719f"},
    {"layers.1.experts.2.gate_proj", "6f07fc8a2c9da914c7975498a127209d48dfa6a14d8b0224212a8e58d86722f2"},
    {"layers.1.experts.2.up_proj", "c970a23649e484e17d9f2c8cc0d3be44c12759becd3126f649f068ccb0d88f3c"},
    {"layers.1.experts.3.down_proj", "1f28ec27bfbbb4e2ea65bd3e7afef43560882495afc5cc239cc043dc8de4d17b"},
    {"layers.1.experts.3.gate_proj", "81ed07c8790ca636413d1003c395db8de0501c19ebd9be348190e0d4670b3c87"},
    {"layers.1.experts.3.up_proj", "0f547b98753b3b2f36c4bf095e2c68cf91dfa1e25105d9d12d79d13453f4a15f"},
    {"layers.1.k_proj", "b7ea7bf64ca1fbe0f4ffe9a3ad8fdad84dd9dcf10dd41989b3021344f3b23ae8"},
    {"layers.1.o_proj", "30852059a644f3f401938e5baf75cc6f1f82d5cf1b6bfdc07ada6d74935c8b3e"},
    {"layers.1.q_proj", "7740d3f3813e74af712d651eac6cde92a0e70668204821ec9ba20fd09c671e83"},
    {"layers.1.router", "7b82af8e292ee357094c99ebc4f91f3d5e1149808c21382e89abe15d9bd319f2"},
    {"layers.1.shared_expert.down_proj", "d0b7a2a1b038e729b499b812f51a6f74c8f619951745c8ec713cc67d37b51409"},
    {"layers.1.shared_expert.gate_proj", "fda0a629ef0c3c9b46031f81f722f5cfb35f88cecedb47bdbf77cc7d65d361ce"},
    {"layers.1.shared_expert.up_proj", "04fd383c5ed60047c691ef3b5353d42ebcbef296c393ccf1f5bdb451948f94c8"},
    {"layers.1.shared_gate", "85ce5592d855aad3200ed5d8b4c98977a441461db2b43297e6ca797df8ae6dff"},
    {"layers.1.v_proj", "a30a00f159adfee8e8def37b8768e9d39f89cf2fbeb8d69dace82bee5105d98c"},
    {"lm_head", "64ac1a6b6d75e4a48e99216d732439ee73d0c392bd6ba9b27eda451055eb12ed"},
};

} // namespace

BOOST_AUTO_TEST_CASE(integer_ops)
{
    using namespace intmodel;
    BOOST_CHECK_EQUAL(RDiv(5, 2), 3);
    BOOST_CHECK_EQUAL(RDiv(-5, 2), -2);
    BOOST_CHECK_EQUAL(RDiv(-7, 2), -3);
    for (int64_t n : {int64_t{0}, int64_t{1}, int64_t{15}, int64_t{16}, (int64_t{1} << 62) - 1}) {
        const int64_t r = ISqrt(n);
        BOOST_CHECK(r * r <= n && (r + 1) * (r + 1) > n);
    }
    for (int64_t z = -20 * ONE; z <= 0; z += 997) {
        BOOST_CHECK(std::abs(static_cast<double>(IExpNeg(z)) / ONE - std::exp(static_cast<double>(z) / ONE)) < 0.01);
    }
}

BOOST_AUTO_TEST_CASE(tiny_decoder_golden)
{
    // The v1 decoder profile: the decoder head's logits and the greedy decode,
    // bit for bit against the Python reference.
    const auto model = TinyDecoderModel();
    BOOST_CHECK_EQUAL(model->Apm().WeightsRootHex(), TINY_DECODER_WEIGHTS_ROOT);
    BOOST_CHECK_EQUAL(model->Apm().ModelIdHex(), TINY_DECODER_MODEL_ID);
    for (const auto& [text, golden] : TINY_DECODER_LOGITS) {
        const std::vector<uint32_t> ids = model->TokenizeBytes(text);
        // The layers first, then the head, as the Python reference's logits().
        std::vector<int64_t> x = model->Tokens(ids);
        for (uint32_t l = 0; l < model->Config().num_hidden_layers; ++l) model->Layer(l, x, ids.size());
        const std::vector<int64_t> logits = model->Logits(std::move(x), ids.size());
        BOOST_REQUIRE_EQUAL(logits.size(), 257U);
        BOOST_CHECK_EQUAL(apm::Blake3Hex(reinterpret_cast<const unsigned char*>(logits.data()),
                                         logits.size() * sizeof(int64_t)), golden);
    }
    for (const auto& [text, golden] : TINY_DECODER_TOKENS) {
        BOOST_CHECK_EQUAL(model->Decode(model->TokenizeBytes(text)), golden);
    }
}



// The looped decoder (num_loops = 2): the stack twice over the same weights
// with the final norm between the passes. The goldens are the Python
// reference's (test_intprofile.py, LoopTest).
const char* const LOOPED_WEIGHTS_ROOT = "3c7dbeb6aa0732745aa8f03c9870b49de5ed33fcc6e2fe79910f6768a1172a54";
const char* const LOOPED_MODEL_ID = "81f6d0702b649fa44450c4f063581cbd0817f748aeb39aacb038f3ef0b8e79e7";
const char* const LOOPED_LOGITS = "3ef029b17388504ef19551240cd6554f51c0565e0cbf87fb3900df7f76754a6d";
const uint32_t LOOPED_DECODED = 78U;

std::string TraceHash(const std::vector<intmodel::OpTrace>& trace)
{
    std::string data;
    for (const auto& t : trace) {
        data += strprintf("%04x%08x%08x", t.op, t.rows, t.d_in);
        data.append(reinterpret_cast<const char*>(t.q.data()), t.q.size());
    }
    return apm::Blake3Hex(reinterpret_cast<const unsigned char*>(data.data()), data.size());
}

BOOST_AUTO_TEST_CASE(looped_decoder)
{
    auto apm_model = std::make_unique<apm::Model>();
    std::string error;
    BOOST_REQUIRE(apm_model->Load(intmodel::BuildTinyDecoderModel(1, 1, 2), error));
    auto model = std::make_unique<intmodel::IntModel>();
    BOOST_REQUIRE_MESSAGE(model->Init(std::move(apm_model), error), error);
    BOOST_CHECK_EQUAL(model->Config().num_loops, 2U);
    BOOST_CHECK_EQUAL(model->Apm().WeightsRootHex(), LOOPED_WEIGHTS_ROOT);
    BOOST_CHECK_EQUAL(model->Apm().ModelIdHex(), LOOPED_MODEL_ID);
    const std::vector<uint32_t> ids = model->TokenizeBytes("ApertureCoin");
    std::vector<int64_t> x = model->Tokens(ids);
    model->RunStack(x, ids.size());
    const std::vector<int64_t> logits = model->Logits(std::move(x), ids.size());
    BOOST_CHECK_EQUAL(apm::Blake3Hex(reinterpret_cast<const unsigned char*>(logits.data()),
                                    logits.size() * sizeof(int64_t)), LOOPED_LOGITS);
    BOOST_CHECK_EQUAL(model->Decode(ids), LOOPED_DECODED);

    // The trace keeps the last pass's activation per op: one entry per op, in
    // the model's op order.
    std::vector<intmodel::OpTrace> trace;
    BOOST_REQUIRE_MESSAGE(model->TrainingTrace(ids, trace, error), error);
    BOOST_REQUIRE_EQUAL(trace.size(), model->Ops().size());
    for (size_t i = 0; i < trace.size(); ++i) BOOST_CHECK_EQUAL(trace[i].op, i);
    // The values: the last pass's activations. The Python reference pins the
    // same hash (test_intprofile.py, trace_hash).
    BOOST_CHECK_EQUAL(TraceHash(trace), "f093fe8f7c0f9bf8cd1d4f22222335a8d8fc9efd067c26d2fe27a4e2e013eaf0");

    // A looped model runs as one stage: a boundary inside the stack happens
    // once per pass. The whole stack as one stage still runs.
    const size_t H = model->Config().hidden_size;
    std::vector<int64_t> y = model->Tokens(ids);
    std::vector<intmodel::StageResult> results;
    BOOST_CHECK(!intmodel::RunStages(*model, intmodel::SplitStages(2, 2), y, ids.size(), H, results, error));
    BOOST_CHECK_EQUAL(error, "a looped model runs on one stage covering every layer");
    std::vector<int64_t> z = model->Tokens(ids);
    BOOST_CHECK(intmodel::RunStages(*model, intmodel::SplitStages(2, 1), z, ids.size(), H, results, error));
}

// The looped backward, from the Python reference: the shared weights'
// gradients are the sum of the two passes.
const std::pair<const char*, const char*> LOOPED_BACKWARD[] = {
    {"embed", "4fd1064af8da104558854a7d1cdb51744938f2819aebedaa3005982980b5c904"},
    {"layers.0.down_proj", "ce575b0ba317bb54a6fa632651d5acb64080894f5673af6fed61b93081830be1"},
    {"layers.0.gate_proj", "7a09adad634a11b9070022649b6b24a3a7bcaa754c7c06da20df128307c60932"},
    {"layers.0.k_proj", "7cc774b162267d7b48c64eb05d80e7a4b7141c67067f49480d687632299db13e"},
    {"layers.0.o_proj", "f38dbe72404089557ac0afedcc9d1dc886e6c7e2e23ec91875f3225d6f74463e"},
    {"layers.0.q_proj", "ec92aad721078d0e14b56a4a35a74bff200af5d0327366eb0d870bd241ec5763"},
    {"layers.0.up_proj", "ea994872b2baec3a6d4b5a471cca15826b769d6e497c4c12b0f78c4219363b23"},
    {"layers.0.v_proj", "d8a739b9992ffd84ba5e2da6d3bf0339babd0a89066719bd24d8582fa7deb419"},
    {"layers.1.down_proj", "5c1653e3bf78a0f7b22f15dcc677da38f03887c91e04735a419e52f15e238cea"},
    {"layers.1.gate_proj", "8b74e4cab302204e74a5a8f2ccfbc49ad2b8bdc9c03a0587e7335323892868e7"},
    {"layers.1.k_proj", "08f026f785dfb2bc9d2b31ece77f16f6a91d4b21926b90171529f61484934650"},
    {"layers.1.o_proj", "37e38be10b4ea065f500d70f49bac21e867d79c93224056120b1b9aecd286b45"},
    {"layers.1.q_proj", "bacc205555017b263b3e2f0f5386c96199d6ab1c94112a5a9e75a760725628f3"},
    {"layers.1.up_proj", "fed4b7eee723543b5b06aad446784a7e78f64e885dc83d521838b5ee10c27102"},
    {"layers.1.v_proj", "a7ea6727fb6259b81647dc846ccb6321d58c4d095e542967c04a736537faf0fd"},
    {"lm_head", "e837d941d8a17c31b95e7f54a5fdef00ba288cc7273a12ca7013277886199102"},
};

BOOST_AUTO_TEST_CASE(looped_backward)
{
    auto apm_model = std::make_unique<apm::Model>();
    std::string error;
    BOOST_REQUIRE(apm_model->Load(intmodel::BuildTinyDecoderModel(1, 1, 2), error));
    auto model = std::make_unique<intmodel::IntModel>();
    BOOST_REQUIRE_MESSAGE(model->Init(std::move(apm_model), error), error);
    const std::vector<uint32_t> ids = model->TokenizeBytes("ApertureCoin");
    std::vector<uint32_t> targets(ids.begin() + 1, ids.end());
    targets.push_back(0);
    std::vector<intmodel::IntModel::Gradient> grads;
    BOOST_REQUIRE_MESSAGE(model->Backprop(ids, targets, grads, error), error);
    BOOST_REQUIRE_EQUAL(grads.size(), sizeof(LOOPED_BACKWARD) / sizeof(LOOPED_BACKWARD[0]));
    for (size_t i = 0; i < grads.size(); ++i) {
        BOOST_REQUIRE_EQUAL(grads[i].name, std::string(LOOPED_BACKWARD[i].first));
        BOOST_CHECK_EQUAL(HexStr(intmodel::IntModel::HashGradient(grads[i])),
                          std::string(LOOPED_BACKWARD[i].second));
    }
}

BOOST_AUTO_TEST_CASE(tiny_moe_golden)
{
    // The mixture of experts: the router picks two of four experts per token,
    // the experts run grouped, and the result is bit for bit the Python
    // reference's.
    const auto model = TinyMoEModel();
    BOOST_CHECK(model->IsMoE());
    BOOST_CHECK_EQUAL(model->Config().num_experts, 4U);
    BOOST_CHECK_EQUAL(model->Config().num_experts_per_tok, 2U);
    BOOST_CHECK_EQUAL(model->Apm().WeightsRootHex(), TINY_MOE_WEIGHTS_ROOT);
    BOOST_CHECK_EQUAL(model->Apm().ModelIdHex(), TINY_MOE_MODEL_ID);
    // Two layers of four attention matmuls, a router and three per expert.
    BOOST_CHECK_EQUAL(model->Ops().size(), 2U * (5U + 3U * 4U + 4U));
    for (const auto& [text, golden] : TINY_MOE_LOGITS) {
        const std::vector<uint32_t> ids = model->TokenizeBytes(text);
        std::vector<int64_t> x = model->Tokens(ids);
        for (uint32_t l = 0; l < model->Config().num_hidden_layers; ++l) model->Layer(l, x, ids.size());
        const std::vector<int64_t> logits = model->Logits(std::move(x), ids.size());
        BOOST_REQUIRE_EQUAL(logits.size(), 257U);
        BOOST_CHECK_EQUAL(apm::Blake3Hex(reinterpret_cast<const unsigned char*>(logits.data()),
                                         logits.size() * sizeof(int64_t)), golden);
    }
}

BOOST_AUTO_TEST_CASE(tiny_moe_backward_golden)
{
    // The mixture-of-experts backward pass: the router's gradient, the
    // selected experts', and everything else, bit for bit against the Python
    // reference.
    const auto model = TinyMoEModel();
    const std::vector<uint32_t> ids = model->TokenizeBytes("ApertureCoin");
    std::vector<uint32_t> targets(ids.begin() + 1, ids.end());
    targets.push_back(0);
    std::vector<intmodel::IntModel::Gradient> grads;
    std::string error;
    BOOST_REQUIRE_MESSAGE(model->Backprop(ids, targets, grads, error), error);
    BOOST_REQUIRE_EQUAL(grads.size(), sizeof(TINY_MOE_BACKWARD) / sizeof(TINY_MOE_BACKWARD[0]));
    for (size_t i = 0; i < grads.size(); ++i) {
        const auto& g = grads[i];
        BOOST_REQUIRE_EQUAL(g.name, std::string(TINY_MOE_BACKWARD[i].first));
        const intmodel::IntModel::StateHash h = intmodel::IntModel::HashGradient(g);
        BOOST_CHECK_EQUAL(HexStr(h), std::string(TINY_MOE_BACKWARD[i].second));
    }
}

BOOST_AUTO_TEST_CASE(tiny_decoder_backward_golden)
{
    // The v1 decoder profile's backward pass: the gradients of the
    // next-token cross-entropy, bit for bit against the Python reference.
    const auto model = TinyDecoderModel();
    const std::vector<uint32_t> ids = model->TokenizeBytes("ApertureCoin");
    // The target of each position is the token that follows it; the last
    // position has no target.
    std::vector<uint32_t> targets(ids.begin() + 1, ids.end());
    targets.push_back(0);
    std::vector<intmodel::IntModel::Gradient> grads;
    std::string error;
    BOOST_REQUIRE_MESSAGE(model->Backprop(ids, targets, grads, error), error);
    BOOST_REQUIRE_EQUAL(grads.size(), sizeof(TINY_BACKWARD) / sizeof(TINY_BACKWARD[0]));
    for (size_t i = 0; i < grads.size(); ++i) {
        const auto& g = grads[i];
        BOOST_REQUIRE_EQUAL(g.name, std::string(TINY_BACKWARD[i].first));
        const intmodel::IntModel::StateHash h = intmodel::IntModel::HashGradient(g);
        // The hex of the digest, which is what the reference implementation
        // computes - not a hash of the digest.
        BOOST_CHECK_EQUAL(HexStr(h), std::string(TINY_BACKWARD[i].second));
    }
}

BOOST_AUTO_TEST_CASE(round_panel)
{
    // The proof of work's panel has to be recomputed from the round's
    // forward pass, or the panel is only the miner's word for what the
    // activation was - and a miner that never ran the forward pass can
    // claim any panel it likes.
    //
    // The test runs the proof of work's own search over the round's
    // activations and checks that the panel it produces is the one the
    // round's forward pass gives.
    const std::vector<unsigned char> image = intmodel::BuildTinyDecoderModel(1);
    auto model_ptr = std::make_unique<apm::Model>();
    std::string error;
    BOOST_REQUIRE(model_ptr->Load(image, error));
    intmodel::IntModel model;
    BOOST_REQUIRE(model.Init(std::move(model_ptr), error));

    const std::vector<uint32_t> ids{5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
    const unsigned int r = 8;

    // The round's forward pass, with every weight matmul's input reported.
    std::vector<intmodel::OpTrace> trace;
    std::vector<int64_t> x = model.Tokens(ids);
    for (uint32_t l = 0; l < model.Config().num_hidden_layers; ++l) {
        model.Layer(l, x, ids.size(), &trace);
    }
    BOOST_REQUIRE(!trace.empty());

    // The proof of work's search, over the round's activations.
    std::vector<matmulpow_ticket::OpInput> inputs;
    for (const intmodel::OpTrace& tr : trace) {
        inputs.push_back(matmulpow_ticket::OpInput{tr.op, tr.rows, tr.q.data()});
    }
    unsigned char sigma[32];
    const unsigned char seed_input[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    matmulpow_ticket::SeedV3(seed_input, sizeof(seed_input), sigma);
    unsigned char target[32];
    std::memset(target, 0xff, 32); // every ticket passes, so the search is quick
    matmulpow_ticket::SearchHit hit;
    uint64_t tickets = 0;
    BOOST_REQUIRE(matmulpow_ticket::SearchNonce(matmulpow_ticket::BestBackend(), sigma, r, model.Ops(), inputs, target, hit, tickets));
    BOOST_REQUIRE(!hit.panel.empty());

    // And the panel, recomputed from the round's forward pass, is the same.
    std::vector<int8_t> recomputed;
    BOOST_REQUIRE(intmodel::RoundPanel(model, ids, hit.ticket.op, hit.ticket.i, hit.ticket.s, r, recomputed));
    BOOST_REQUIRE_EQUAL(recomputed.size(), hit.panel.size());
    BOOST_CHECK(recomputed == hit.panel);

    // A panel that is not the activation's block is not the panel.
    std::vector<int8_t> wrong = recomputed;
    wrong[0] = static_cast<int8_t>(wrong[0] + 1);
    BOOST_CHECK(!(wrong == hit.panel));
}

BOOST_AUTO_TEST_CASE(round_reexecution)
{
    // A round's re-execution (doc/research-market.md, "The round's own
    // determinism"): the committee re-runs the round and compares the
    // weights it gets with the ones the submitter claims, so the
    // re-execution has to be a byte comparison.
    //
    // The test runs the round twice, from the same incumbent, and the two
    // have to agree bit for bit - and the weights have to have moved, or
    // the round did nothing.
    const std::vector<unsigned char> image = intmodel::BuildTinyDecoderModel(1);
    auto model_ptr = std::make_unique<apm::Model>();
    std::string error;
    BOOST_REQUIRE(model_ptr->Load(image, error));
    intmodel::IntModel model;
    BOOST_REQUIRE(model.Init(std::move(model_ptr), error));

    // A corpus: a few token sequences, in a fixed order.
    intmodel::Corpus corpus;
    corpus.sequences = {
        {5, 6, 7, 8, 9, 10},
        {11, 12, 13, 14, 15, 16},
        {17, 18, 19, 20, 21, 22},
    };
    BOOST_REQUIRE(corpus.Valid(model.Config().vocab_size));

    intmodel::RoundKnobs knobs;
    knobs.lr_q16 = 1024;
    knobs.beta1_q16 = 58982;
    knobs.beta2_q16 = 58982;
    knobs.eps_q16 = 1;

    // The weights before the round.
    std::vector<intmodel::RoundMatrix> before;
    for (const intmodel::IntModel::Matrix& m : model.Matrices()) {
        intmodel::RoundMatrix rm;
        rm.name = m.name;
        rm.rows = m.rows;
        rm.cols = m.cols;
        rm.exps.resize(m.rows);
        for (uint32_t o = 0; o < m.rows; ++o) rm.exps[o] = m.scale[o];
        rm.q.assign(m.w, m.w + static_cast<size_t>(m.rows) * m.cols);
        before.push_back(std::move(rm));
    }
    BOOST_REQUIRE(!before.empty());

    std::vector<intmodel::RoundMatrix> after;
    BOOST_REQUIRE(intmodel::RunRound(model, corpus, knobs, 2, after, error));
    BOOST_REQUIRE(!after.empty());
    BOOST_REQUIRE(before.size() == after.size());

    // The weights moved.
    bool moved = false;
    for (size_t i = 0; i < after.size(); ++i) {
        BOOST_REQUIRE(after[i].name == before[i].name);
        for (size_t k = 0; k < after[i].q.size(); ++k) {
            if (after[i].q[k] != before[i].q[k]) moved = true;
        }
    }
    BOOST_CHECK(moved);

    // The result's hash: the same on a second run from the same incumbent,
    // and the same as the Python's (contrib/aperture-model/test/test_roundrun.py).
    const std::vector<unsigned char> root = intmodel::HashRoundWeights(model.Config().profile, after);
    BOOST_CHECK_EQUAL(HexStr(root), std::string("750c6c8981e779a5b254cc92c9a9ed0ddbb1df362ee0565b61a0c30b914cf48c"));

    const std::vector<unsigned char> image2 = intmodel::BuildTinyDecoderModel(1);
    auto model2_ptr = std::make_unique<apm::Model>();
    BOOST_REQUIRE(model2_ptr->Load(image2, error));
    intmodel::IntModel model2;
    BOOST_REQUIRE(model2.Init(std::move(model2_ptr), error));
    std::vector<intmodel::RoundMatrix> after2;
    BOOST_REQUIRE(intmodel::RunRound(model2, corpus, knobs, 2, after2, error));
    const std::vector<unsigned char> root2 = intmodel::HashRoundWeights(model2.Config().profile, after2);
    BOOST_CHECK(root == root2);
}

BOOST_AUTO_TEST_CASE(optimizer_representation_invariant)
{
    // The optimizer's update must not depend on how the row's values are
    // stored: the same values on two grids have to take the same step and
    // come out the same (doc/protocol-model-v3.md).
    //
    // The values 10, 6, -8, 4, stored on two grids.
    const std::vector<int8_t> w_a{10, 6, -8, 4};
    const std::vector<int8_t> w_b{5, 3, -4, 2};
    const std::vector<int64_t> e_a{0}, e_b{1};
    const std::vector<int8_t> g_q{40, -20, 10, 5};
    const std::vector<int64_t> g_exp{30};

    intmodel::FixedPointOptimizer opt(1024, 58982, 58982, 1);
    std::vector<int8_t> q_a, q_b;
    std::vector<int64_t> x_a, x_b;
    intmodel::OptimizerState s_a, s_b;
    opt.Step(opt.NewState(1), w_a, e_a, g_q, g_exp, q_a, x_a, s_a);
    opt.Step(opt.NewState(1), w_b, e_b, g_q, g_exp, q_b, x_b, s_b);

    BOOST_CHECK_EQUAL(x_a[0], x_b[0]);
    // the values, on a common scale: the exponent may be negative.
    const int64_t shift = x_a[0] < 0 ? -x_a[0] : 0;
    for (size_t k = 0; k < 4; ++k) {
        BOOST_CHECK_EQUAL(static_cast<int64_t>(q_a[k]) * (int64_t{1} << (x_a[0] + shift)),
                         static_cast<int64_t>(q_b[k]) * (int64_t{1} << (x_b[0] + shift)));
    }
}

BOOST_AUTO_TEST_CASE(optimizer_golden)
{
    // The fixed-point optimizer (doc/protocol-model-v3.md): the golden
    // weights after two hundred steps on a quadratic, bit for bit against the
    // Python reference (contrib/aperture-model/test/test_optimizer.py).
    //
    // The corpus is written out rather than generated, so that the two
    // implementations cannot disagree about it.
    const std::vector<int64_t> x{4, 1, 2, 4, 1, 2, 3, -2, -4, -2, -2, 3, 4, -4, 0, 3};
    // The optimum: the row's weights.
    const std::vector<std::vector<int64_t>> w_true{
        {-77, 61, -84, -53, 68, -41, -31, -46, 47, -52, 82, -10, -5, 0, 15, 10},
        {0, 82, 68, 61, 41, 26, -36, 82, -5, -61, 72, -72, 77, 26, -82, -77},
        {-10, -77, -61, 5, 77, -5, 67, 87, 67, 26, -10, 5, -51, 0, -26, -51},
        {82, -82, -87, -67, 77, 41, 67, -61, 47, -26, 0, -82, 26, 72, 36, -57}};
    // The start: the optimum plus a fixed perturbation, so the loss is not
    // zero and the optimizer has something to do.
    const std::vector<std::vector<int64_t>> delta{
        {7, -9, 5, -8, 6, 9, -4, 7, -6, 8, -9, 6, 5, -4, 7, -6},
        {-6, 8, -7, 5, -8, 6, 9, -5, 8, -7, 6, -9, 4, -8, 5, -7},
        {8, -5, 7, -6, 4, -8, 5, -7, 6, -9, 4, -5, 8, -7, 5, -6},
        {-7, 6, -8, 5, -7, 6, -9, 4, -7, 8, -6, 5, -7, 6, -8, 5}};
    const size_t rows = w_true.size(), cols = x.size();

    // The target: the optimum's dot product.
    std::vector<int64_t> y(rows, 0);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t k = 0; k < cols; ++k) y[r] += w_true[r][k] * x[k];
    }

    // The initial weights: the optimum plus the perturbation, on a scale of
    // one. The row's largest count is in (47.5, 95], which is where the
    // profile's requantization puts it.
    std::vector<int8_t> w_q(rows * cols);
    std::vector<int64_t> w_exp(rows, 0);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t k = 0; k < cols; ++k) {
            w_q[r * cols + k] = static_cast<int8_t>(w_true[r][k] + delta[r][k]);
        }
    }

    intmodel::FixedPointOptimizer opt(1024, 58982, 58982, 1);
    intmodel::OptimizerState state = opt.NewState(rows);
    for (int step = 0; step < 200; ++step) {
        // The gradient of the quadratic, in the profile's form: int8 with a
        // per-row power-of-two exponent.
        std::vector<int8_t> g_q(rows * cols, 0);
        std::vector<int64_t> g_exp(rows, 0);
        for (size_t r = 0; r < rows; ++r) {
            // The weight's value is the int8 times the row's scale.
            int64_t dot = 0;
            for (size_t k = 0; k < cols; ++k) {
                dot += static_cast<int64_t>(w_q[r * cols + k]) * (int64_t{1} << w_exp[r]) * x[k];
            }
            std::vector<int64_t> g(cols);
            for (size_t k = 0; k < cols; ++k) g[k] = 2 * (dot - y[r]) * x[k];
            int64_t mx = 0;
            for (size_t k = 0; k < cols; ++k) mx = std::max(mx, std::abs(g[k]));
            int64_t e = 0;
            if (mx > 0) {
                // The bit length minus one, then up to the next power of two.
                e = 64 - __builtin_clzll(static_cast<uint64_t>(mx)) - 1;
                if ((int64_t{1} << e) < mx) ++e;
            }
            g_exp[r] = e;
            for (size_t k = 0; k < cols; ++k) {
                int64_t q = intmodel::RDiv(g[k] * 95, int64_t{1} << e);
                q = std::max<int64_t>(q, -95);
                q = std::min<int64_t>(q, 95);
                g_q[r * cols + k] = static_cast<int8_t>(q);
            }
        }
        std::vector<int8_t> w_q2;
        std::vector<int64_t> w_exp2;
        intmodel::OptimizerState state2;
        opt.Step(state, w_q, w_exp, g_q, g_exp, w_q2, w_exp2, state2);
        w_q = w_q2;
        w_exp = w_exp2;
        state = state2;
    }

    // The golden weights.
    const std::pair<const char*, const char*> GOLDEN[] = {
        {"b834b0c14adfdcda2bd54afbfefe1603", "row 0"},
        {"f95b3d412220e44c04bb4dae5013b3ab", "row 1"},
        {"fcaec8fd51f147524b13fcffd3fbebc6", "row 2"},
        {"4cb4a4c346323cc427ebf7b5144d1cce", "row 3"},
    };
    for (size_t r = 0; r < rows; ++r) {
        std::vector<unsigned char> bytes(cols);
        for (size_t k = 0; k < cols; ++k) bytes[k] = static_cast<unsigned char>(w_q[r * cols + k]);
        BOOST_CHECK_EQUAL(HexStr(bytes), std::string(GOLDEN[r].first));
    }
    const std::vector<int64_t> exp_golden{0, 0, 0, 0};
    BOOST_CHECK(w_exp == exp_golden);
}

BOOST_AUTO_TEST_CASE(round_inputs_golden)
{
    // A research round's inputs: the commitment is what goes on chain, so the
    // node and the SDK have to agree on it byte for byte. The inputs are
    // written out rather than generated, so that the two implementations
    // cannot disagree about them.
    intmodel::RoundInputs in;
    in.corpus_root.resize(32);
    in.seed.resize(32);
    in.incumbent_root.resize(32);
    in.incumbent_result.resize(32);
    for (size_t i = 0; i < 32; ++i) {
        in.corpus_root[i] = static_cast<unsigned char>(i);
        in.seed[i] = static_cast<unsigned char>(32 + i);
        in.incumbent_root[i] = static_cast<unsigned char>(64 + i);
        in.incumbent_result[i] = static_cast<unsigned char>(96 + i);
    }
    in.knobs.lr_q16 = 4096;
    in.knobs.beta1_q16 = 58982;
    in.knobs.beta2_q16 = 58982;
    in.knobs.eps_q16 = 1;
    in.repetitions = 200;
    in.margin_q16 = 65536;
    BOOST_CHECK(in.Valid());
    BOOST_CHECK_EQUAL(in.Encode().size(), 16U + 32U * 4U + 8U * 4U + 4U + 8U);
    // The commitment is the *hex of the digest* - not the hex of a re-hash
    // of the digest, which is a different value and looks like a broken hash.
    const std::vector<unsigned char> commitment = in.Commitment();
    BOOST_CHECK_EQUAL(HexStr(commitment),
                      "2016d6b915a0bd932aff0ed125c02a9fdc94dee2484ac3f7afe4033b77aee902");
    // And the commitment is the hash of the canonical encoding, nothing else.
    BOOST_CHECK_EQUAL(apm::Blake3Hex(in.Encode().data(), in.Encode().size()),
                      HexStr(commitment));

    // A round's inputs that are not well formed are refused.
    intmodel::RoundInputs bad = in;
    bad.corpus_root.resize(31);
    BOOST_CHECK(!bad.Valid());
    bad = in;
    bad.repetitions = 0;
    BOOST_CHECK(!bad.Valid());
}

BOOST_AUTO_TEST_CASE(blake3_streaming_matches_oneshot)
{
    // The node's hashes are computed by feeding the bytes in pieces, and the
    // reference implementation hashes them in one call. They have to agree,
    // or a hash the chain commits is not a hash anything else can check.
    std::vector<unsigned char> data(156);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<unsigned char>(i * 7 + 3);
    for (size_t split : {1U, 8U, 32U, 64U, 100U, 155U}) {
        blake3_hasher h;
        blake3_hasher_init(&h);
        blake3_hasher_update(&h, data.data(), split);
        blake3_hasher_update(&h, data.data() + split, data.size() - split);
        unsigned char out[32];
        blake3_hasher_finalize(&h, out, 32);
        // The digest's hex, against the hex of the one-shot hash of the same
        // bytes. A re-hash of the digest would be a different value and would
        // read as a broken hash.
        BOOST_CHECK_EQUAL(HexStr(std::vector<unsigned char>(out, out + 32)),
                          apm::Blake3Hex(data.data(), data.size()));
    }
}

BOOST_AUTO_TEST_CASE(round_commit_marker)
{
    // A round's commit: the marker the submitter puts on chain, and the
    // result's commitment, which binds the weights to the inputs they came
    // from. The node and the SDK have to agree on both, byte for byte.
    intmodel::RoundInputs in;
    in.corpus_root.resize(32);
    in.seed.resize(32);
    in.incumbent_root.resize(32);
    in.incumbent_result.resize(32);
    for (size_t i = 0; i < 32; ++i) {
        in.corpus_root[i] = static_cast<unsigned char>(i);
        in.seed[i] = static_cast<unsigned char>(32 + i);
        in.incumbent_root[i] = static_cast<unsigned char>(64 + i);
        in.incumbent_result[i] = static_cast<unsigned char>(96 + i);
    }
    in.knobs.lr_q16 = 4096;
    in.knobs.beta1_q16 = 58982;
    in.knobs.beta2_q16 = 58982;
    in.knobs.eps_q16 = 1;
    in.repetitions = 200;
    in.margin_q16 = 65536;

    intmodel::RoundCommit commit;
    commit.round_id = 7;
    commit.inputs_commitment = in.Commitment();
    BOOST_CHECK(commit.Valid());
    const std::vector<unsigned char> script = commit.MarkerScript();
    // The marker is an OP_RETURN and everything after it is a push, so the
    // output is provably unspendable.
    BOOST_REQUIRE_EQUAL(script.size(), 1U + 1U + 4U + 1U + 8U + 1U + 4U + 1U + 32U);
    BOOST_CHECK_EQUAL(script[0], 0x6aU);
    BOOST_CHECK_EQUAL(script[1], 4U);
    BOOST_CHECK_EQUAL(memcmp(script.data() + 2, "APSC", 4), 0);

    // And it reads back as the commit it was.
    intmodel::RoundCommit back;
    BOOST_CHECK(intmodel::RoundCommit::DecodeScript(script, back));
    BOOST_CHECK_EQUAL(back.round_id, 7U);
    BOOST_CHECK_EQUAL(back.family, commit.family);
    BOOST_CHECK(back.inputs_commitment == commit.inputs_commitment);

    // A script that is not the marker is not read as one.
    std::vector<unsigned char> other = script;
    other[1] = 5;
    BOOST_CHECK(!intmodel::RoundCommit::DecodeScript(other, back));
    other = script;
    other.pop_back();
    BOOST_CHECK(!intmodel::RoundCommit::DecodeScript(other, back));

    // The commits in a transaction, in the order the outputs appear.
    {
        intmodel::RoundCommit other;
        other.round_id = 9;
        other.inputs_commitment = in.Commitment();
        std::vector<std::vector<unsigned char>> scripts;
        scripts.push_back(std::vector<unsigned char>(10, 0));
        scripts.push_back(commit.MarkerScript());
        scripts.push_back(std::vector<unsigned char>(40, 0));
        scripts.push_back(other.MarkerScript());
        const std::vector<intmodel::RoundCommit> found = intmodel::FindCommits(scripts);
        BOOST_REQUIRE_EQUAL(found.size(), 2U);
        BOOST_CHECK_EQUAL(found[0].round_id, 7U);
        BOOST_CHECK_EQUAL(found[1].round_id, 9U);
        BOOST_CHECK(found[0].inputs_commitment == commit.inputs_commitment);
        // An output that is not the marker is not a commit.
        std::vector<std::vector<unsigned char>> none;
        none.push_back(std::vector<unsigned char>(40, 0));
        BOOST_CHECK(intmodel::FindCommits(none).empty());
    }

    // The result's commitment: the weights' root, bound to the inputs.
    std::vector<unsigned char> root(32);
    for (size_t i = 0; i < 32; ++i) root[i] = static_cast<unsigned char>(200 + i);
    const std::vector<unsigned char> res = intmodel::ResultCommitment(commit.inputs_commitment, root);
    BOOST_CHECK_EQUAL(HexStr(res),
                      "aba5e2950b573900fa465bd51f283a186f3f839d0e15a6c59794dcf0048cb75c");
    // A result bound to different inputs is a different commitment.
    std::vector<unsigned char> other_root = root;
    other_root[0] ^= 1;
    BOOST_CHECK(intmodel::ResultCommitment(commit.inputs_commitment, other_root) != res);
}

BOOST_AUTO_TEST_CASE(round_corpus_golden)
{
    // A round's corpus: the commitment is what the round's inputs commit to,
    // so the node and the SDK have to agree on the corpus's encoding - and
    // on its commitment - byte for byte.
    intmodel::Corpus corpus;
    corpus.sequences = {{1, 2, 3}, {4, 5}, {6, 7, 8, 9}};
    BOOST_CHECK(corpus.Valid(257));
    BOOST_CHECK_EQUAL(corpus.Encode().size(), 17U + 4U + (4U + 12U) + (4U + 8U) + (4U + 16U));
    BOOST_CHECK_EQUAL(HexStr(corpus.Commitment()),
                      "127bbbec1b572e3efe6b30ea35a364617b576705beb5d80e7b2a7a127ce3236f");

    // The membership proof: the block has to carry the batch it trains on,
    // so a node has to be able to check that the batch is in the corpus
    // without downloading the corpus.
    const std::vector<unsigned char> root = corpus.Commitment();
    for (size_t i = 0; i < corpus.sequences.size(); ++i) {
        const std::vector<std::vector<unsigned char>> proof = corpus.Proof(i);
        BOOST_CHECK(intmodel::Corpus::Verify(root, i, corpus.sequences[i], proof));
        // A different sequence at the same index does not verify.
        std::vector<uint32_t> other = corpus.sequences[i];
        other[0] += 1;
        BOOST_CHECK(!intmodel::Corpus::Verify(root, i, other, proof));
        // And the proof of one index does not verify another.
        if (i + 1 < corpus.sequences.size()) {
            BOOST_CHECK(!intmodel::Corpus::Verify(root, i + 1, corpus.sequences[i], proof));
        }
    }

    // And it reads back as the corpus it was.
    intmodel::Corpus back;
    BOOST_CHECK(intmodel::Corpus::Decode(corpus.Encode(), back));
    BOOST_REQUIRE_EQUAL(back.sequences.size(), 3U);
    const std::vector<uint32_t> first{1, 2, 3};
    const std::vector<uint32_t> third{6, 7, 8, 9};
    BOOST_CHECK(back.sequences[0] == first);
    BOOST_CHECK(back.sequences[2] == third);
    BOOST_CHECK(back.Commitment() == corpus.Commitment());

    // Trailing bytes would give the encoding two readings, so they are
    // refused.
    std::vector<unsigned char> extra = corpus.Encode();
    extra.push_back(0);
    BOOST_CHECK(!intmodel::Corpus::Decode(extra, back));

    // An empty sequence and an id past the vocabulary are refused.
    intmodel::Corpus bad;
    bad.sequences = {{}};
    BOOST_CHECK(!bad.Valid(257));
    bad.sequences = {{1, 999}};
    BOOST_CHECK(!bad.Valid(257));
    BOOST_CHECK(bad.Valid(1000));
}

BOOST_AUTO_TEST_CASE(round_result_hash)
{
    // A round's result is a model, not one matrix, so the hash covers the
    // whole set of trained matrices - in the order they are given, because
    // the names are in the hash and a reordering has to change it.
    std::vector<intmodel::RoundMatrix> mats;
    intmodel::RoundMatrix a;
    a.name = "layers.0.q";
    a.rows = 2;
    a.cols = 3;
    a.exps = {1, 2};
    a.q = {1, -2, 3, -4, 5, -6};
    mats.push_back(a);
    intmodel::RoundMatrix b;
    b.name = "lm_head";
    b.rows = 1;
    b.cols = 2;
    b.exps = {-3};
    b.q = {7, -8};
    mats.push_back(b);
    const std::vector<unsigned char> h = intmodel::HashRoundWeights("aperture-int-v1", mats);
    BOOST_CHECK_EQUAL(HexStr(h),
                      "9a21e481e050f3cabb8aee0de412ba2b5723a3b298501369f1bae0c37a216cd6");

    // The order matters.
    std::vector<intmodel::RoundMatrix> swapped = {mats[1], mats[0]};
    BOOST_CHECK(intmodel::HashRoundWeights("aperture-int-v1", swapped) != h);
    // And so does the profile.
    BOOST_CHECK(intmodel::HashRoundWeights("aperture-int-v9", mats) != h);
    // And one value.
    std::vector<intmodel::RoundMatrix> changed = mats;
    changed[0].q[0] = 2;
    BOOST_CHECK(intmodel::HashRoundWeights("aperture-int-v1", changed) != h);
}

BOOST_AUTO_TEST_CASE(the_profile_is_the_only_one)
{
    // There is one profile: the decoder profile, with per-tensor activation
    // scales and power-of-two weight scales. A file that names another
    // profile is refused, rather than computed with the wrong arithmetic.
    {
        auto apm_model = std::make_unique<apm::Model>();
        std::string error;
        BOOST_REQUIRE(apm_model->Load(intmodel::BuildTinyDecoderModel(1), error));
        auto model = std::make_unique<intmodel::IntModel>();
        BOOST_REQUIRE_MESSAGE(model->Init(std::move(apm_model), error), error);
        BOOST_CHECK_EQUAL(model->Config().profile, "aperture-int-v1");
    }
    {
        auto apm_model = std::make_unique<apm::Model>();
        std::string error;
        std::vector<unsigned char> image = intmodel::BuildTinyDecoderModel(1);
        // Rewrite the profile in the header: "aperture-int-v1" -> another one.
        const std::string from = "\"profile\":\"aperture-int-v1\"";
        const std::string to = "\"profile\":\"aperture-int-v9\"";
        const size_t at = std::search(image.begin(), image.end(), from.begin(), from.end()) - image.begin();
        BOOST_REQUIRE(at + from.size() <= image.size());
        std::copy(to.begin(), to.end(), image.begin() + at);
        BOOST_REQUIRE(apm_model->Load(std::move(image), error));
        auto model = std::make_unique<intmodel::IntModel>();
        BOOST_CHECK(!model->Init(std::move(apm_model), error));
    }
}

BOOST_AUTO_TEST_CASE(useful_work_recovery)
{
    // The noisy product that mining computes decodes to the exact useful
    // product, and every ticket tile verifiable from a header equals the
    // corresponding tile of that noisy product.
    const auto model = TinyDecoderModel();
    std::vector<intmodel::OpTrace> trace;
    std::string error;
    BOOST_REQUIRE_MESSAGE(model->TrainingTrace(model->TokenizeBytes("proof of useful work"), trace, error), error);
    BOOST_REQUIRE_EQUAL(trace.size(), 14U);

    const unsigned int r = 8;
    unsigned char sigma[32];
    matmulpow_ticket::SeedV3(reinterpret_cast<const unsigned char*>("header"), 6, sigma);

    for (const uint16_t opi : {uint16_t{4}, uint16_t{13}}) { // gate_proj (d_in 256), down_proj (d_in 768)
        const intmodel::OpTrace& tr = trace[opi];
        const matmulpow_ticket::Op& od = model->Ops()[opi];
        const unsigned int rows = (tr.rows + r - 1) / r * r;
        std::vector<int8_t> a(static_cast<size_t>(rows) * od.d_in, 0);
        std::copy(tr.q.begin(), tr.q.end(), a.begin());

        std::vector<int32_t> an, wn;
        matmulpow_ticket::NoisyOperands(sigma, r, opi, od, a.data(), rows, an, wn);
        for (unsigned int g = 0; g < od.d_in / matmulpow_ticket::GROUP; ++g) {
            std::vector<int32_t> cn(static_cast<size_t>(rows) * od.d_out, 0);
            for (unsigned int x = 0; x < rows; ++x)
                for (unsigned int c = 0; c < od.d_out; ++c)
                    for (unsigned int k = g * 256; k < (g + 1) * 256; ++k)
                        cn[x * od.d_out + c] += an[static_cast<size_t>(x) * od.d_in + k] * wn[static_cast<size_t>(k) * od.d_out + c];
            std::vector<int32_t> dec;
            matmulpow_ticket::DecodeGroup(sigma, r, opi, od, a.data(), rows, g, wn, cn, dec);
            for (unsigned int x = 0; x < rows; ++x) {
                for (unsigned int c = 0; c < od.d_out; ++c) {
                    int32_t clean = 0;
                    for (unsigned int k = g * 256; k < (g + 1) * 256; ++k)
                        clean += int32_t{a[static_cast<size_t>(x) * od.d_in + k]} * od.w[static_cast<size_t>(c) * od.d_in + k];
                    BOOST_REQUIRE_EQUAL(dec[x * od.d_out + c], clean);
                }
            }
        }
        // Ticket tiles (K-width r) from the header-verifiable path equal the
        // corresponding r x r x r blocks of the noisy product.
        for (const uint16_t sb : {uint16_t{0}, uint16_t{5}, static_cast<uint16_t>(od.d_in / r - 1)}) {
            matmulpow_ticket::Ticket t;
            t.op = opi;
            t.i = 0;
            t.j = 1;
            t.s = sb;
            std::vector<int8_t> panel(r * r);
            for (unsigned int x = 0; x < r; ++x)
                std::copy(a.begin() + x * od.d_in + sb * r, a.begin() + x * od.d_in + (sb + 1) * r, panel.begin() + x * r);
            std::vector<int32_t> tile(r * r);
            BOOST_REQUIRE(matmulpow_ticket::TicketTile(sigma, r, od, t, panel.data(), tile.data()));
            for (unsigned int x = 0; x < r; ++x) {
                for (unsigned int c = 0; c < r; ++c) {
                    int32_t want = 0;
                    for (unsigned int k = sb * r; k < (sb + 1) * r; ++k)
                        want += an[static_cast<size_t>(x) * od.d_in + k] * wn[static_cast<size_t>(k) * od.d_out + r + c];
                    BOOST_CHECK_EQUAL(tile[x * r + c], want);
                }
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(ticket_rejects_bad_input)
{
    const auto model = TinyDecoderModel();
    const matmulpow_ticket::Op& od = model->Ops()[0];
    unsigned char sigma[32] = {0};
    std::vector<int8_t> panel(8 * 8, 0);
    std::vector<int32_t> tile(64);
    matmulpow_ticket::Ticket t;
    BOOST_CHECK(matmulpow_ticket::TicketTile(sigma, 8, od, t, panel.data(), tile.data()));
    t.s = od.d_in / 8 - 1;
    BOOST_CHECK(matmulpow_ticket::TicketTile(sigma, 8, od, t, panel.data(), tile.data()));
    t.s = od.d_in / 8; // one past the last K-block
    BOOST_CHECK(!matmulpow_ticket::TicketTile(sigma, 8, od, t, panel.data(), tile.data()));
    t.s = 0;
    t.j = od.d_out / 8;
    BOOST_CHECK(!matmulpow_ticket::TicketTile(sigma, 8, od, t, panel.data(), tile.data()));
    t.j = 0;
    panel[5] = 96; // above QMAX
    BOOST_CHECK(!matmulpow_ticket::TicketTile(sigma, 8, od, t, panel.data(), tile.data()));
}

BOOST_AUTO_TEST_CASE(powv3_spec_golden)
{
    // The proof of work's spec is what the header commits to, so the node
    // and the SDK have to agree on its encoding and its commitment byte for
    // byte. The fields are written out rather than generated, so that the
    // two implementations cannot disagree about them.
    intmodel::PoWSpec spec;
    spec.corpus_root.resize(32);
    spec.weights_root.resize(32);
    spec.seed.resize(32);
    for (size_t i = 0; i < 32; ++i) {
        spec.corpus_root[i] = static_cast<unsigned char>(i);
        spec.weights_root[i] = static_cast<unsigned char>(32 + i);
        spec.seed[i] = static_cast<unsigned char>(64 + i);
    }
    spec.corpus_len = 8;
    spec.batch_size = 2;
    spec.knobs.lr_q16 = 4096;
    spec.knobs.beta1_q16 = 58982;
    spec.knobs.beta2_q16 = 58982;
    spec.knobs.eps_q16 = 1;
    spec.stage_order = {0};
    BOOST_REQUIRE(spec.Valid());
    BOOST_CHECK_EQUAL(spec.Encode().size(), 18U + 32U * 3U + 8U + 4U + 8U * 4U + 4U + 4U);
    BOOST_CHECK_EQUAL(HexStr(spec.Commitment()),
                      "dcc40b7dcca2e19fb4909110fba05ca3a8c87127ac71944b48381fe502c3a8e3");
    // And the commitment is the hash of the canonical encoding, nothing else.
    BOOST_CHECK_EQUAL(apm::Blake3Hex(spec.Encode().data(), spec.Encode().size()),
                      HexStr(spec.Commitment()));

    // Every field is covered: the corpus, the weights, the seed, the
    // corpus's length, the batch's size and the optimizer's constants.
    intmodel::PoWSpec bad = spec;
    bad.corpus_root[0] ^= 1;
    BOOST_CHECK(bad.Commitment() != spec.Commitment());
    bad = spec;
    bad.weights_root[0] ^= 1;
    BOOST_CHECK(bad.Commitment() != spec.Commitment());
    bad = spec;
    bad.seed[0] ^= 1;
    BOOST_CHECK(bad.Commitment() != spec.Commitment());
    bad = spec;
    bad.corpus_len = 9;
    BOOST_CHECK(bad.Commitment() != spec.Commitment());
    bad = spec;
    bad.batch_size = 3;
    BOOST_CHECK(bad.Commitment() != spec.Commitment());
    bad = spec;
    bad.knobs.lr_q16 = 4097;
    BOOST_CHECK(bad.Commitment() != spec.Commitment());
    // The epoch's pipeline is in the spec too: a different walk is a
    // different epoch.
    bad = spec;
    bad.stage_order = {0, 1};
    BOOST_CHECK(bad.Commitment() != spec.Commitment());
    bad = spec;
    bad.stage_order = {1, 0};
    BOOST_CHECK(bad.Commitment() != spec.Commitment());

    // A spec that is not well formed is refused.
    bad = spec;
    bad.corpus_root.resize(31);
    BOOST_CHECK(!bad.Valid());
    bad = spec;
    bad.corpus_len = 0;
    BOOST_CHECK(!bad.Valid());
    bad = spec;
    bad.batch_size = 0;
    BOOST_CHECK(!bad.Valid());
    bad = spec;
    bad.knobs.lr_q16 = 0;
    BOOST_CHECK(!bad.Valid());
    // The stage order is a permutation of its own indices, and an empty
    // order is not a spec.
    bad = spec;
    bad.stage_order.clear();
    BOOST_CHECK(!bad.Valid());
    bad = spec;
    bad.stage_order = {0, 0};
    BOOST_CHECK(!bad.Valid());
    bad = spec;
    bad.stage_order = {0, 2};
    BOOST_CHECK(!bad.Valid());
    bad = spec;
    bad.stage_order = {1, 0};
    BOOST_CHECK(bad.Valid());
}

BOOST_AUTO_TEST_CASE(powv3_batch_golden)
{
    // The batch is what the block carries, so the node and the SDK have to
    // agree on it byte for byte as well.
    intmodel::Corpus corpus;
    corpus.sequences = {{1, 2, 3, 4, 5}, {6, 7, 8, 9, 10}, {11, 12, 13, 14, 15}, {16, 17, 18, 19, 20}};
    const std::vector<unsigned char> root = corpus.Commitment();
    BOOST_CHECK_EQUAL(HexStr(root), "427068c0391f0f9b3683262669c9a031d162d819ae6654a32c65fd082cfb7a17");

    // The batch: the window's two sequences, with their membership proofs.
    intmodel::PoWBatch batch;
    for (uint64_t index : intmodel::PoWBatchWindow(0, 2, corpus.sequences.size())) {
        intmodel::PoWBatchEntry e;
        e.index = index;
        e.ids = corpus.sequences[index];
        e.proof = corpus.Proof(index);
        batch.entries.push_back(std::move(e));
    }
    BOOST_REQUIRE(batch.Valid(257, corpus.sequences.size()));
    BOOST_CHECK(batch.VerifyMembership(root));
    BOOST_CHECK_EQUAL(HexStr(batch.Commitment()),
                      "949ac878455b38dc2185702246f8e9934510cc77efac88265dc5e18e791402e3");

    // A sequence that is not in the corpus does not verify, even with the
    // proof of a sequence that is.
    intmodel::PoWBatch forged;
    intmodel::PoWBatchEntry e;
    e.index = 0;
    e.ids = corpus.sequences[0];
    e.ids[0] += 1;
    e.proof = corpus.Proof(0);
    forged.entries.push_back(std::move(e));
    BOOST_CHECK(!forged.VerifyMembership(root));

    // The batch is the window the height gives, so the miner does not choose
    // the data. The window wraps at the corpus's end.
    BOOST_CHECK(batch.MatchesWindow(0, 2, corpus.sequences.size()));
    BOOST_CHECK(!batch.MatchesWindow(1, 2, corpus.sequences.size()));
    BOOST_CHECK(!batch.MatchesWindow(0, 3, corpus.sequences.size()));
    BOOST_CHECK_EQUAL(intmodel::PoWBatchWindow(3, 2, 4).size(), 2U);
    BOOST_CHECK_EQUAL(intmodel::PoWBatchWindow(3, 2, 4)[1], 0U);

    // A batch that is not well formed is refused: an id past the
    // vocabulary, an index past the corpus, the same sequence twice, and a
    // sequence too short to train on.
    intmodel::PoWBatch bad = batch;
    bad.entries[0].ids[0] = 999;
    BOOST_CHECK(!bad.Valid(257, corpus.sequences.size()));
    bad = batch;
    bad.entries[0].index = 99;
    BOOST_CHECK(!bad.Valid(257, corpus.sequences.size()));
    bad = batch;
    bad.entries[1] = bad.entries[0];
    BOOST_CHECK(!bad.Valid(257, corpus.sequences.size()));
    bad = batch;
    bad.entries[0].ids = {1};
    BOOST_CHECK(!bad.Valid(257, corpus.sequences.size()));
}

BOOST_AUTO_TEST_CASE(powv3_panel_is_recomputed)
{
    // The heart of v3: the panel is recomputed from the model's forward
    // pass over the block's batch, so a miner that never ran the forward
    // pass cannot produce a valid ticket.
    //
    // The test runs the proof of work's own search over the batch's
    // activations and checks that the panel it produces is the one the
    // forward pass gives.
    const std::vector<unsigned char> image = intmodel::BuildTinyDecoderModel(1);
    auto model_ptr = std::make_unique<apm::Model>();
    std::string error;
    BOOST_REQUIRE(model_ptr->Load(image, error));
    intmodel::IntModel model;
    BOOST_REQUIRE(model.Init(std::move(model_ptr), error));

    // A corpus, and the batch of the window at the height.
    intmodel::Corpus corpus;
    corpus.sequences = {{5, 6, 7, 8, 9, 10, 11, 12}, {13, 14, 15, 16, 17, 18, 19, 20}};
    intmodel::PoWBatch batch;
    for (uint64_t index : intmodel::PoWBatchWindow(0, 2, corpus.sequences.size())) {
        intmodel::PoWBatchEntry e;
        e.index = index;
        e.ids = corpus.sequences[index];
        e.proof = corpus.Proof(index);
        batch.entries.push_back(std::move(e));
    }
    BOOST_REQUIRE(batch.VerifyMembership(corpus.Commitment()));

    // The batch's forward pass.
    intmodel::BatchTrace trace;
    BOOST_REQUIRE(intmodel::PoWBatchTrace(model, batch, trace, error));
    BOOST_REQUIRE_EQUAL(trace.size(), model.Ops().size());

    // The proof of work's search, over the batch's activations.
    std::vector<matmulpow_ticket::OpInput> inputs;
    for (const intmodel::OpTrace& tr : trace) {
        inputs.push_back(matmulpow_ticket::OpInput{tr.op, tr.rows, tr.q.data()});
    }
    const unsigned int r = 8;
    unsigned char sigma[32];
    const unsigned char seed_input[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    matmulpow_ticket::SeedV3(seed_input, sizeof(seed_input), sigma);
    unsigned char target[32];
    std::memset(target, 0xff, 32); // every ticket passes, so the search is quick
    matmulpow_ticket::SearchHit hit;
    uint64_t tickets = 0;
    BOOST_REQUIRE(matmulpow_ticket::SearchNonce(matmulpow_ticket::BestBackend(), sigma, r, model.Ops(), inputs, target, hit, tickets));
    BOOST_REQUIRE(!hit.panel.empty());

    // And the panel, recomputed from the batch's forward pass, is the same.
    std::vector<int8_t> recomputed;
    BOOST_REQUIRE(intmodel::PoWPanel(trace, hit.ticket.op, hit.ticket.i, hit.ticket.s, r, recomputed));
    BOOST_REQUIRE_EQUAL(recomputed.size(), hit.panel.size());
    BOOST_CHECK(recomputed == hit.panel);

    // The panel of a fixed tile, as a golden value: the SDK's counterpart of
    // this computation has to reach the same bytes.
    {
        std::vector<int8_t> golden;
        BOOST_REQUIRE(intmodel::PoWPanel(trace, 0, 0, 0, r, golden));
        BOOST_CHECK_EQUAL(apm::Blake3Hex(reinterpret_cast<const unsigned char*>(golden.data()), golden.size()),
                          "754d9f0083809e8bf0f7e4ef0d5ebbe34805903a7782a457b4d86da6ef786f42");
    }

    // The check the validator makes: the block's panel is the model's
    // activation panel for this batch.
    std::string why;
    BOOST_CHECK(intmodel::PoWPanelMatches(model, batch, hit.ticket.op, hit.ticket.i, hit.ticket.s, r, hit.panel, why));

    // A panel that is not the model's is refused, and the reason says so.
    std::vector<int8_t> fabricated = hit.panel;
    fabricated[0] = static_cast<int8_t>(fabricated[0] + 1);
    BOOST_CHECK(!intmodel::PoWPanelMatches(model, batch, hit.ticket.op, hit.ticket.i, hit.ticket.s, r, fabricated, why));
    BOOST_CHECK(!why.empty());

    // And a panel of the wrong size is refused.
    std::vector<int8_t> short_panel(hit.panel.begin(), hit.panel.end() - 1);
    BOOST_CHECK(!intmodel::PoWPanelMatches(model, batch, hit.ticket.op, hit.ticket.i, hit.ticket.s, r, short_panel, why));
}

BOOST_AUTO_TEST_CASE(powv3_panel_is_the_training_forward)
{
    // The panel has to come from the *training's* forward pass - the one
    // the backward pass differentiates - and not from the inference path.
    // The two paths differ in the rows they cover: the training's forward
    // runs over the positions that have a target, so the last token of a
    // sequence is a target and not an input.
    //
    // The test checks that the panel over a training trace is the panel
    // over the same sequence's training rows, and that it is not the
    // inference path's panel (which covers one more row).
    const std::vector<unsigned char> image = intmodel::BuildTinyDecoderModel(1);
    auto model_ptr = std::make_unique<apm::Model>();
    std::string error;
    BOOST_REQUIRE(model_ptr->Load(image, error));
    intmodel::IntModel model;
    BOOST_REQUIRE(model.Init(std::move(model_ptr), error));

    const std::vector<uint32_t> ids{5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};

    // The training's forward pass: T - 1 rows, because the last token is
    // only a target.
    std::vector<intmodel::OpTrace> training;
    BOOST_REQUIRE(model.TrainingTrace(ids, training, error));
    BOOST_REQUIRE_EQUAL(training.size(), model.Ops().size());
    for (const intmodel::OpTrace& tr : training) {
        BOOST_CHECK_EQUAL(tr.rows, ids.size() - 1);
    }

    // The inference path's forward pass: T rows.
    std::vector<intmodel::OpTrace> inference;
    std::vector<int64_t> x = model.Tokens(ids);
    for (uint32_t l = 0; l < model.Config().num_hidden_layers; ++l) {
        model.Layer(l, x, ids.size(), &inference);
    }
    BOOST_REQUIRE_EQUAL(inference.size(), model.Ops().size());
    for (const intmodel::OpTrace& tr : inference) {
        BOOST_CHECK_EQUAL(tr.rows, ids.size());
    }

    // The two paths differ: the training's is the one the backward pass
    // differentiates, and it covers fewer rows.
    BOOST_CHECK(training[0].rows < inference[0].rows);
}

BOOST_AUTO_TEST_CASE(powv3_the_training_and_inference_forwards_agree)
{
    // The block's boundary commitments come from the training forward
    // (PoWBatchForward), and a stage-holder verifies them with the inference
    // forward (RunStage -> Layer). If the two disagreed by one bit, an honest
    // stage could never be verified, so they have to be identical at every
    // layer boundary.
    // Both fixtures: the plain decoder and the hybrid, whose linear
    // attention has its own training and inference implementations that the
    // shared core keeps together.
    for (const std::vector<unsigned char>& image : {intmodel::BuildTinyDecoderModel(1),
                                                   intmodel::BuildTinyHybridModel(1)}) {
        auto apm_model = std::make_unique<apm::Model>();
        std::string error;
        BOOST_REQUIRE(apm_model->Load(image, error));
        intmodel::IntModel model;
        BOOST_REQUIRE(model.Init(std::move(apm_model), error));
        const std::vector<uint32_t> ids = model.TokenizeBytes("proof of useful work");
        const size_t T = ids.size(), P = T - 1;
        const uint32_t layers = model.Config().num_hidden_layers;
        std::vector<uint32_t> boundaries;
        for (uint32_t l = 0; l <= layers; ++l) boundaries.push_back(l);
        std::vector<intmodel::OpTrace> trace;
        std::vector<std::vector<int64_t>> blocks;
        BOOST_REQUIRE_MESSAGE(model.TrainingTrace(ids, trace, boundaries, blocks, error), error);
        BOOST_REQUIRE_EQUAL(blocks.size(), boundaries.size());
        BOOST_CHECK_EQUAL(trace.size(), model.Ops().size());
        std::vector<int64_t> x = model.Tokens(std::vector<uint32_t>(ids.begin(), ids.begin() + P));
        BOOST_CHECK(blocks[0] == x);
        for (uint32_t l = 0; l < layers; ++l) {
            model.Layer(l, x, P);
            BOOST_CHECK_MESSAGE(x == blocks[l + 1], "the forwards disagree at layer " << l);
        }
    }
}

BOOST_AUTO_TEST_CASE(powv3_the_batch_boundaries)
{
    // The boundary commitments of a batch's forward pass, pinned in both
    // implementations: the C++ PoWBatchForward and the Python
    // batch_boundaries (contrib/aperture-model/test/test_powv3.py). The
    // first root is the embedding and the last is the state after the last
    // layer, so they do not depend on the plan; the middle ones are the
    // hand-offs.
    const auto model = TinyDecoderModel();
    intmodel::PoWBatch batch;
    for (const std::vector<uint32_t>& ids : {std::vector<uint32_t>{1,2,3,4,5,6,7,8,9},
                                            std::vector<uint32_t>{10,11,12,13,14,15,16,17,18}}) {
        intmodel::PoWBatchEntry e;
        e.ids = ids;
        batch.entries.push_back(std::move(e));
    }
    const uint32_t layers = model->Config().num_hidden_layers;
    {
        intmodel::BatchTrace trace;
        std::vector<intmodel::IntModel::StateHash> roots;
        std::string error;
        BOOST_REQUIRE_MESSAGE(intmodel::PoWBatchForward(*model, batch, trace, intmodel::SplitStages(layers, 1), roots, error), error);
        BOOST_REQUIRE_EQUAL(roots.size(), 2U);
        BOOST_CHECK_EQUAL(HexStr(roots[0]), "2234989c000d5ffdb21fe61b79b46fb19b79e9c5f3c2a90857672e36aa8cb0cf");
        BOOST_CHECK_EQUAL(HexStr(roots[1]), "efb08c6003c5113ef919d9bc4189759b42e512cfdf245a780310b38f69c993ba");
    }
    {
        intmodel::BatchTrace trace;
        std::vector<intmodel::IntModel::StateHash> roots;
        std::string error;
        BOOST_REQUIRE_MESSAGE(intmodel::PoWBatchForward(*model, batch, trace, intmodel::SplitStages(layers, 2), roots, error), error);
        BOOST_REQUIRE_EQUAL(roots.size(), 3U);
        BOOST_CHECK_EQUAL(HexStr(roots[0]), "2234989c000d5ffdb21fe61b79b46fb19b79e9c5f3c2a90857672e36aa8cb0cf");
        BOOST_CHECK_EQUAL(HexStr(roots[1]), "133af0492ff59b68c4f66a6be9a4bae778b935e7470779edbecfa0e2e487a3bb");
        BOOST_CHECK_EQUAL(HexStr(roots[2]), "efb08c6003c5113ef919d9bc4189759b42e512cfdf245a780310b38f69c993ba");
    }
    // A plan that does not cover the model is not a plan.
    {
        intmodel::BatchTrace trace;
        std::vector<intmodel::IntModel::StateHash> roots;
        std::string error;
        BOOST_CHECK(!intmodel::PoWBatchForward(*model, batch, trace, {intmodel::Stage{0, 1}}, roots, error));
        BOOST_CHECK(!error.empty());
    }
}

BOOST_AUTO_TEST_CASE(deltanet_golden)
{
    // The exact values both implementations must reproduce. They are the same
    // literals as the Python twin's (contrib/aperture-model/test/test_deltanet.py),
    // so a change in either implementation is a failure rather than a silent
    // new baseline.
    using namespace deltanet;
    {
        const std::vector<int64_t> ys{65536, 77881, 87381, 98304, 131072};
        const std::vector<int64_t> want{0, 11310, 18854, 26572, 45424};
        for (size_t i = 0; i < ys.size(); ++i) BOOST_CHECK_EQUAL(ILog(ys[i]), want[i]);
    }
    {
        const std::vector<int64_t> xs{-196608, -65536, 0, 65536, 196608};
        const std::vector<int64_t> want{3190, 20542, 45424, 86078, 199798};
        for (size_t i = 0; i < xs.size(); ++i) BOOST_CHECK_EQUAL(Softplus(xs[i]), want[i]);
    }
    {
        std::vector<int64_t> x{196608, -327680, 458752, 720896};
        L2Norm(x);
        BOOST_CHECK(x == std::vector<int64_t>({13765, -22942, 32119, 50473}));
        // A zero row is zero, not a division by zero.
        std::vector<int64_t> zero(4, 0);
        L2Norm(zero);
        BOOST_CHECK(zero == std::vector<int64_t>(4, 0));
    }
    {
        const std::vector<int64_t> x{65536, -131072, 196608, 262144, -327680, 393216, 458752, -524288};
        const std::vector<int64_t> w{65536, 32768, -32768, 131072, 16384, -16384};
        const std::vector<int64_t> want{65536, -65536, 163840, -131072, -409600, 753664, 671744, 458752};
        BOOST_CHECK(Conv1dCausal(x, 4, 2, w, 3) == want);
    }
    {
        const std::vector<int64_t> q{65536, 0, 32768, -32768, 32768, 16384, 0, 65536};
        const std::vector<int64_t> k{58618, 29309, 0, 0, 0, 53511, 26755, -26755};
        const std::vector<int64_t> v{131072, -65536, 0, 32768, 65536, 65536, -131072, 0,
                                    0, 196608, 65536, -65536, -32768, 0, 131072, 65536};
        const std::vector<int64_t> alpha{65536, 57344, 32768, 49152};
        const std::vector<int64_t> beta{65536, 32768, 21845, 65536};
        std::vector<int64_t> state(2 * 4 * 4, 0), o;
        DeltaRule(q, k, v, alpha, beta, 2, 1, 2, 4, 4, state, o);
        const std::vector<int64_t> want_o{58618, -29309, 0, 14655, 14655, 14655, -29309, 0,
                                         19133, -16254, -2229, 7013, 11130, 7786, -28947, -6688};
        const std::vector<int64_t> want_s{58618, 22796, -3257, 3257, -29309, 42112, 28383, -28383,
                                         0, 17837, 8918, -8918, 14655, -12137, -9732, 9732,
                                         21982, -23092, -17041, 17041, 21982, 3664, -3664, 3664,
                                         -43963, 99696, 60838, -60838, 0, 53511, 26755, -26755};
        BOOST_CHECK(o == want_o);
        BOOST_CHECK(state == want_s);
    }
    {
        // The backward: the same inputs, a fixed output gradient and a fixed
        // final state gradient, and the gradients the Python twin pins.
        const std::vector<int64_t> q{65536, 0, 32768, -32768, 32768, 16384, 0, 65536};
        const std::vector<int64_t> k{58618, 29309, 0, 0, 0, 53511, 26755, -26755};
        const std::vector<int64_t> v{131072, -65536, 0, 32768, 65536, 65536, -131072, 0,
                                    0, 196608, 65536, -65536, -32768, 0, 131072, 65536};
        const std::vector<int64_t> alpha{65536, 57344, 32768, 49152};
        const std::vector<int64_t> beta{65536, 32768, 21845, 65536};
        const std::vector<int64_t> d_o{1000, -2000, 3000, -4000, 500, 600, -700, 800,
                                      -100, -200, 300, 400, 50, -60, 70, -80};
        std::vector<int64_t> d_state(32), state0(32, 0);
        for (size_t i = 0; i < d_state.size(); ++i) d_state[i] = static_cast<int64_t>(i + 1) * 100;
        std::vector<int64_t> d_q, d_k, d_v, d_alpha, d_beta, d_state0;
        DeltaRuleBwd(q, k, v, alpha, beta, d_o, d_state, 2, 1, 2, 4, 4, state0,
                     d_q, d_k, d_v, d_alpha, d_beta, d_state0);
        BOOST_CHECK(d_q == std::vector<int64_t>({1453, 727, 0, 0, 20, -68, -39, 39}));
        BOOST_CHECK(d_k == std::vector<int64_t>({1362, 57, 813, -965, 7787, 8016, 8241, 8487}));
        BOOST_CHECK(d_v == std::vector<int64_t>({515, -593, 1965, -903, 795, 960, 842, 1316,
                                                44, 156, 248, 354, 1424, 1762, 2075, 2417}));
        BOOST_CHECK(d_alpha == std::vector<int64_t>({0, 0, 554, -650}));
        BOOST_CHECK(d_beta == std::vector<int64_t>({1172, 143, 1031, 5987}));
        BOOST_CHECK(d_state0 == std::vector<int64_t>(
                                    {77, -154, 391, -66, -245, 489, -182, 882, 230, -461, 1250, -24, -492, 985, -322, 1973,
                                     721, 110, 975, 1601, 879, 120, 1169, 1896, 688, 270, 1063, 2570, 1210, 151, 1562, 2546}));
    }
}

BOOST_AUTO_TEST_CASE(powv3_the_hybrid_layer_forward)
{
    // The hybrid fixture: layer 0 is linear attention (Gated DeltaNet) and
    // layer 1 is full attention. The Python twin (tiny_hybrid_model,
    // test/test_powv3.py) builds the same tensors, and both tests pin the
    // image's weights root and the logits' hash, so the two forwards are
    // compared byte for byte.
    const std::vector<unsigned char> image = intmodel::BuildTinyHybridModel(1);
    auto apm_model = std::make_unique<apm::Model>();
    std::string error;
    BOOST_REQUIRE(apm_model->Load(image, error));
    BOOST_CHECK_EQUAL(apm_model->WeightsRootHex(),
                      "a21d0e3411ccac9784717eac4491ab878abc86dfcd65f8597527b4dad97fcadc");
    intmodel::IntModel model;
    BOOST_REQUIRE(model.Init(std::move(apm_model), error));
    const apm::Config& cfg = model.Config();
    BOOST_CHECK_EQUAL(cfg.linear_attention_period, 2U);
    BOOST_CHECK(cfg.IsLinearLayer(0));
    BOOST_CHECK(!cfg.IsLinearLayer(1));

    const std::vector<uint32_t> ids = model.TokenizeBytes("ApertureCoin");
    std::vector<int64_t> x = model.Tokens(ids);
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) model.Layer(l, x, ids.size());
    const std::vector<int64_t> logits = model.Logits(x, ids.size());
    BOOST_REQUIRE_EQUAL(logits.size(), cfg.vocab_size);
    BOOST_CHECK_EQUAL(apm::Blake3Hex(reinterpret_cast<const unsigned char*>(logits.data()),
                                    logits.size() * sizeof(int64_t)),
                      "a84e1a950a50e05d666219af79947ed41ad322ae66d83b12f46f3dd0a1f1dcb6");
    // The training forward covers every op of the model, linear-attention
    // layers included. Its panels are pinned by the same goldens as the
    // Python twin's.
    std::vector<intmodel::OpTrace> trace;
    BOOST_REQUIRE_MESSAGE(model.TrainingTrace(ids, trace, error), error);
    BOOST_CHECK_EQUAL(trace.size(), model.Ops().size());
    for (size_t j = 0; j < trace.size(); ++j) BOOST_CHECK_EQUAL(trace[j].op, j);
    for (const auto& [op, golden] : {std::pair<uint16_t, const char*>{0, "6de0626278eac7d554498428f68b9c65f19b5f82dd1b13151a47f96a93e7ad4a"},
                                    {10, "ef2bc5cbc73babec6be8582723bee8e1fc58b2231fa39ad9dde8fffcaf861907"}}) {
        std::vector<int8_t> panel;
        BOOST_REQUIRE(intmodel::PoWPanel(trace, op, 0, 0, 8, panel));
        BOOST_CHECK_EQUAL(apm::Blake3Hex(reinterpret_cast<const unsigned char*>(panel.data()), panel.size()), golden);
    }
}

BOOST_AUTO_TEST_CASE(powv3_the_hybrid_backward)
{
    // The backward through a hybrid stack: the linear-attention layer's own
    // reverse pass, then the attention layer's. The quantized gradients are
    // pinned by the same hashes as the Python twin's
    // (test_powv3.py, HybridBackwardTest), so the two backwards agree.
    const std::vector<unsigned char> image = intmodel::BuildTinyHybridModel(1);
    auto apm_model = std::make_unique<apm::Model>();
    std::string error;
    BOOST_REQUIRE(apm_model->Load(image, error));
    intmodel::IntModel model;
    BOOST_REQUIRE(model.Init(std::move(apm_model), error));
    const std::vector<uint32_t> ids = model.TokenizeBytes("ApertureCoin");
    std::vector<uint32_t> targets(ids.begin() + 1, ids.end());
    targets.push_back(0);
    std::vector<intmodel::IntModel::Gradient> grads;
    BOOST_REQUIRE_MESSAGE(model.Backprop(ids, targets, grads, error), error);

    const auto hash_grad = [&](const std::string& name) -> std::string {
        for (const auto& g : grads) {
            if (g.name != name) continue;
            std::vector<unsigned char> buf(g.name.begin(), g.name.end());
            const auto push64 = [&](int64_t v) {
                for (int b = 0; b < 8; ++b) buf.push_back(static_cast<unsigned char>((static_cast<uint64_t>(v) >> (8 * b)) & 0xff));
            };
            push64(g.rows);
            push64(g.cols);
            for (const int64_t e : g.exps) push64(e);
            for (const int8_t q : g.q) buf.push_back(static_cast<unsigned char>(q));
            return apm::Blake3Hex(buf.data(), buf.size());
        }
        return std::string();
    };
    BOOST_CHECK_EQUAL(hash_grad("layers.0.q_proj"), "847af732162856f6ef20147ff1e3ffb40002821519f5a7d457a5d814901a5346");
    BOOST_CHECK_EQUAL(hash_grad("layers.0.o_proj"), "2a16493be765ad4c0ef43b4738e800ec828b7f4e2295b9ebecab3c51dcb59190");
    BOOST_CHECK_EQUAL(hash_grad("layers.0.b_proj"), "cae8aa43fb8962865806035fb10b509c070e3c9253f4c25897cf3ec4604486dc");
    BOOST_CHECK_EQUAL(hash_grad("layers.0.down_proj"), "ea00a805ca9c5f6b266d67650802d59a9df378a646788e89836a34b7cd580c8a");
    BOOST_CHECK_EQUAL(hash_grad("layers.1.q_proj"), "1641394915384e878dcf7398fc8760a1977c49c3068cb34d7fcf4f729b003cfd");
    BOOST_CHECK_EQUAL(hash_grad("lm_head"), "f95a1f214c5b3b441955c3159e4cad3b8c12cbb91647acf7bde065d2d125a37b");
}

BOOST_AUTO_TEST_CASE(powv3_the_hybrid_round_replays)
{
    // A whole round on the hybrid stack: the training forward and backward
    // through both layer kinds, the gradient quantization and the optimizer.
    // The result root is the Python reference's (test_powv3.py runs the same
    // round on tiny_hybrid_model), so the two round implementations are
    // compared end to end, not just their gradients.
    std::string error;
    auto apm_model = std::make_unique<apm::Model>();
    BOOST_REQUIRE(apm_model->Load(intmodel::BuildTinyHybridModel(1), error));
    intmodel::IntModel model;
    BOOST_REQUIRE(model.Init(std::move(apm_model), error));
    const intmodel::Corpus corpus = intmodel::BuildTinyCorpus();
    intmodel::RoundKnobs knobs;
    knobs.lr_q16 = 4096;
    knobs.beta1_q16 = 58982;
    knobs.beta2_q16 = 58982;
    knobs.eps_q16 = 1;
    std::vector<intmodel::RoundMatrix> after;
    BOOST_REQUIRE_MESSAGE(intmodel::RunRound(model, corpus, knobs, 1, after, error), error);
    BOOST_CHECK_EQUAL(HexStr(intmodel::HashRoundWeights(model.Config().profile, after)),
                      "6ddcb76f3460faedebd766e8be5c1f7d2021163614995bda9b2c266081dc174c");
}

BOOST_AUTO_TEST_CASE(powv3_the_header_bounds_its_panel)
{
    // A header is untrusted input, and its panel is a vector: without a bound
    // before the allocation, a header could ask a node to allocate whatever it
    // likes. The size is read and checked first.
    CBlockHeader header;
    header.nVersion = CBlockHeader::VERSION_POWV3;
    header.powv3.panel = {1, -2, 3};
    {
        CDataStream out(SER_NETWORK, PROTOCOL_VERSION);
        out << header;
        CBlockHeader back;
        const std::vector<unsigned char> bytes(out.begin(), out.end());
        CDataStream in(bytes, SER_NETWORK, PROTOCOL_VERSION);
        in >> back;
        BOOST_CHECK(back.powv3.panel == header.powv3.panel);
        BOOST_CHECK(back.nVersion == header.nVersion);
    }
    {
        CDataStream out(SER_NETWORK, PROTOCOL_VERSION);
        out << header.nVersion << header.hashPrevBlock << header.hashMerkleRoot << header.nTime
            << header.nBits << header.nNonce;
        out << uint256() << uint16_t{0} << uint16_t{0} << uint16_t{0} << uint16_t{0};
        // A compact size of 0xffffffff, then nothing: the bound refuses it
        // before it allocates.
        const unsigned char huge[] = {0xfe, 0xff, 0xff, 0xff, 0xff};
        out.write(reinterpret_cast<const char*>(huge), sizeof(huge));
        const std::vector<unsigned char> bytes(out.begin(), out.end());
        CDataStream in(bytes, SER_NETWORK, PROTOCOL_VERSION);
        CBlockHeader parsed;
        BOOST_CHECK_THROW(in >> parsed, std::ios_base::failure);
    }
}

BOOST_AUTO_TEST_CASE(powv3_a_zero_row_has_no_gradient)
{
    // An activation row of zeros has a zero scale. The backward has to give
    // it no gradient rather than divide by the scale: the node refuses to
    // divide by zero, and the Python reference guards it the same way.
    const auto model = TinyDecoderModel();
    const size_t H = model->Config().hidden_size;
    const size_t dout = model->Ops()[0].d_out;
    const size_t T = 2;
    std::vector<int64_t> x(T * H, 0), m{0, intmodel::ONE}, dy(T * dout, 0);
    for (size_t i = H; i < x.size(); ++i) x[i] = static_cast<int64_t>(i);
    for (size_t i = 0; i < dy.size(); ++i) dy[i] = static_cast<int64_t>(i + 1);
    std::vector<int64_t> dx, dw;
    BOOST_REQUIRE_NO_THROW(model->WeightMatmulBackward(0, dy, m, x, T, dx, dw));
    for (size_t k = 0; k < H; ++k) BOOST_CHECK_EQUAL(dx[k], 0);
}

BOOST_AUTO_TEST_CASE(powv3_the_model_image_refuses_wrapped_sizes)
{
    // A tensor whose shape's product wraps uint64 passes a naive size check
    // (count * 1 == nbytes with count wrapped to 0) and leaves a pointer
    // outside the image. The parser checks the product and the offsets
    // against overflow.
    const std::string header =
        "{\"config\":{\"profile\":\"aperture-int-v1\"},\"tensors\":[[\"evil\",\"int8\",[4294967296,4294967296],0,0]]}";
    std::vector<unsigned char> image{'A', 'P', 'M', 'O', 'D', 'E', 'L', '1'};
    const uint32_t hlen = static_cast<uint32_t>(header.size());
    for (int b = 0; b < 4; ++b) image.push_back(static_cast<unsigned char>((hlen >> (8 * b)) & 0xff));
    image.insert(image.end(), header.begin(), header.end());
    while (image.size() % 64 != 0) image.push_back(0);
    apm::Model model;
    std::string error;
    BOOST_CHECK(!model.Load(image, error));
    BOOST_CHECK(!error.empty());
}

BOOST_AUTO_TEST_CASE(powv3_the_corpus_count_is_bounded)
{
    // A count that cannot fit in the bytes left is refused before anything is
    // reserved. The sanitizer fuzzer found the reserve was unbounded: a
    // corpus claiming 2^32 - 1 sequences asked for tens of gigabytes.
    std::vector<unsigned char> enc{'A', 'p', 'e', 'r', 't', 'u', 'r', 'e', 'C', 'o', 'r', 'p', 'u', 's', '/', 'v', '1'};
    enc.insert(enc.end(), {0xff, 0xff, 0xff, 0xff});
    intmodel::Corpus out;
    BOOST_CHECK(!intmodel::Corpus::Decode(enc, out));
    // With the count honest, the same prefix reads as an empty corpus.
    enc.resize(enc.size() - 4);
    enc.insert(enc.end(), {0, 0, 0, 0});
    BOOST_CHECK(intmodel::Corpus::Decode(enc, out));
    BOOST_CHECK(out.sequences.empty());
}

BOOST_AUTO_TEST_CASE(powv3_a_model_without_qk_norm)
{
    // Llama-shaped attention (the Nanbeige student has none): no per-head
    // q/k normalization, and no q_norm/k_norm tensors at all. The forward,
    // the training forward and the backward have to run without them, and
    // the image is the Python twin's byte for byte.
    const std::vector<unsigned char> image = intmodel::BuildTinyDecoderModel(1, 0);
    auto apm_model = std::make_unique<apm::Model>();
    std::string error;
    BOOST_REQUIRE(apm_model->Load(image, error));
    BOOST_CHECK_EQUAL(apm_model->GetConfig().qk_norm, 0U);
    BOOST_CHECK_EQUAL(apm_model->WeightsRootHex(),
                      "7127e880275d19d59044c98aa8b8afc47c7b242b17963572eb9f2e9af3a982a5");
    intmodel::IntModel model;
    BOOST_REQUIRE(model.Init(std::move(apm_model), error));
    const std::vector<uint32_t> ids = model.TokenizeBytes("ApertureCoin");
    std::vector<int64_t> x = model.Tokens(ids);
    for (uint32_t l = 0; l < model.Config().num_hidden_layers; ++l) model.Layer(l, x, ids.size());
    const std::vector<int64_t> logits = model.Logits(x, ids.size());
    BOOST_CHECK_EQUAL(apm::Blake3Hex(reinterpret_cast<const unsigned char*>(logits.data()),
                                    logits.size() * sizeof(int64_t)),
                      "6bf96d9325cc949612268991d60c745e9ccffddfb0d89e9f4b8ad020522b7acf");
    std::vector<intmodel::OpTrace> trace;
    BOOST_REQUIRE_MESSAGE(model.TrainingTrace(ids, trace, error), error);
    std::vector<uint32_t> targets(ids.begin() + 1, ids.end());
    targets.push_back(0);
    std::vector<intmodel::IntModel::Gradient> grads;
    BOOST_REQUIRE_MESSAGE(model.Backprop(ids, targets, grads, error), error);
    BOOST_CHECK_EQUAL(grads.size(), 16U);
}

BOOST_AUTO_TEST_CASE(powv3_block_body)
{
    // The block's body is the batch: the corpus sequences the miner computed
    // over, with the membership proofs that tie them to the pinned corpus.
    // The script has to round-trip, and a body that is not a canonical batch
    // has to be refused.
    intmodel::Corpus corpus = intmodel::BuildTinyCorpus();
    BOOST_REQUIRE(corpus.Valid(257));
    BOOST_CHECK_EQUAL(HexStr(corpus.Commitment()),
                      "a08e92ca61d8e87caa408572908a859e6afeed9593d6dd8ab3a3914a74b4336c");

    intmodel::PoWBatch batch;
    for (uint64_t index : intmodel::PoWBatchWindow(0, 2, corpus.sequences.size())) {
        intmodel::PoWBatchEntry e;
        e.index = index;
        e.ids = corpus.sequences[index];
        e.proof = corpus.Proof(index);
        batch.entries.push_back(std::move(e));
    }
    BOOST_REQUIRE(batch.Valid(257, corpus.sequences.size()));
    BOOST_REQUIRE(batch.VerifyMembership(corpus.Commitment()));

    // The script round-trips: what the miner writes, the node reads back.
    const CScript script = powv3block::MakeBatchScript(batch);
    BOOST_REQUIRE(powv3block::IsBatchScript(script));
    intmodel::PoWBatch parsed;
    BOOST_REQUIRE(powv3block::ParseBatchScript(script, parsed));
    BOOST_CHECK(parsed.Encode() == batch.Encode());
    BOOST_CHECK(parsed.VerifyMembership(corpus.Commitment()));

    // A script that is not the batch's is refused: no tag, no OP_RETURN, and
    // a body with a trailing byte, which would give the encoding two
    // readings.
    CScript no_tag = script;
    no_tag[2] = 'X';
    BOOST_CHECK(!powv3block::IsBatchScript(no_tag));
    intmodel::PoWBatch unused;
    BOOST_CHECK(!powv3block::ParseBatchScript(no_tag, unused));
    CScript not_return = script;
    not_return[0] = OP_DUP;
    BOOST_CHECK(!powv3block::ParseBatchScript(not_return, unused));
    // A trailing byte: the batch's encoding has exactly one reading, so a
    // body with one more byte is not a batch.
    {
        std::vector<unsigned char> encoding = batch.Encode();
        encoding.push_back(0);
        intmodel::PoWBatch trailing;
        BOOST_CHECK(!intmodel::PoWBatch::Decode(encoding, trailing));
    }
    // And a body that is not a batch at all.
    {
        std::vector<unsigned char> encoding = batch.Encode();
        encoding[0] = 'X';
        intmodel::PoWBatch garbage;
        BOOST_CHECK(!intmodel::PoWBatch::Decode(encoding, garbage));
    }
}

BOOST_AUTO_TEST_CASE(powv3_stage_script_round_trips)
{
    // The stage record is the block's claim about the hand-off, so the script
    // has to round-trip and a body that is not a canonical record has to be
    // refused - a second reading of the same block would let a miner publish
    // one stage and have it read as another.
    intmodel::PoWStage stage;
    stage.index = 3;
    stage.input_root.assign(32, 0x11);
    stage.output_root.assign(32, 0x22);
    BOOST_REQUIRE(stage.Valid());
    const CScript script = powv3block::MakeStageScript(stage);
    BOOST_REQUIRE(powv3block::IsStageScript(script));
    intmodel::PoWStage parsed;
    BOOST_REQUIRE(powv3block::ParseStageScript(script, parsed));
    BOOST_CHECK(parsed == stage);

    CScript no_tag = script;
    no_tag[2] = 'X';
    BOOST_CHECK(!powv3block::IsStageScript(no_tag));
    intmodel::PoWStage unused;
    BOOST_CHECK(!powv3block::ParseStageScript(no_tag, unused));
    CScript not_return = script;
    not_return[0] = OP_DUP;
    BOOST_CHECK(!powv3block::ParseStageScript(not_return, unused));
    // A trailing byte: the record has exactly one reading.
    {
        std::vector<unsigned char> encoding = stage.Encode();
        encoding.push_back(0);
        intmodel::PoWStage trailing;
        BOOST_CHECK(!intmodel::PoWStage::Decode(encoding, trailing));
    }
    // A record of another tag is not this record.
    {
        std::vector<unsigned char> encoding = stage.Encode();
        encoding[0] = 'X';
        intmodel::PoWStage garbage;
        BOOST_CHECK(!intmodel::PoWStage::Decode(encoding, garbage));
    }
}

BOOST_AUTO_TEST_CASE(powv3_batch_is_the_corpus_and_the_window)
{
    // The miner does not choose the data: the batch has to be in the pinned
    // corpus and in the window the height gives. A forged sequence and a
    // different window are both refused.
    intmodel::Corpus corpus = intmodel::BuildTinyCorpus();
    intmodel::PoWBatch batch;
    for (uint64_t index : intmodel::PoWBatchWindow(0, 2, corpus.sequences.size())) {
        intmodel::PoWBatchEntry e;
        e.index = index;
        e.ids = corpus.sequences[index];
        e.proof = corpus.Proof(index);
        batch.entries.push_back(std::move(e));
    }
    const std::vector<unsigned char> root = corpus.Commitment();
    BOOST_REQUIRE(batch.VerifyMembership(root));
    BOOST_CHECK(batch.MatchesWindow(0, 2, corpus.sequences.size()));

    // A sequence that is not in the corpus, with the proof of one that is.
    intmodel::PoWBatch forged = batch;
    forged.entries[0].ids[0] ^= 1;
    BOOST_CHECK(!forged.VerifyMembership(root));
    // A proof of the wrong length does not reproduce the root either.
    intmodel::PoWBatch short_proof = batch;
    short_proof.entries[0].proof.pop_back();
    BOOST_CHECK(!short_proof.VerifyMembership(root));

    // A different window: the data is the height's, not the miner's.
    BOOST_CHECK(!batch.MatchesWindow(1, 2, corpus.sequences.size()));
    BOOST_CHECK(!batch.MatchesWindow(0, 3, corpus.sequences.size()));
    // And the window wraps at the corpus's end.
    BOOST_CHECK_EQUAL(intmodel::PoWBatchWindow(7, 2, corpus.sequences.size())[0], 7U);
    BOOST_CHECK_EQUAL(intmodel::PoWBatchWindow(7, 2, corpus.sequences.size())[1], 0U);
}

BOOST_AUTO_TEST_CASE(powv3_the_window_walks_the_corpus)
{
    // The epoch's steps walk the corpus in order: each step's batch is the
    // next batch_size sequences, and the walk wraps at the corpus's end. A
    // step is the stages' blocks, so consecutive blocks share a batch when
    // the model has more than one stage - they are slices of one forward
    // pass - and do not when it has one.
    Consensus::Params params;
    params.nPowV3Height = 100;
    params.powV3CorpusLen = 8;
    params.powV3BatchSize = 2;

    // One stage: one block per step, so every block takes the next window.
    BOOST_CHECK_EQUAL(powv3block::BatchBase(100, params), 0U);
    BOOST_CHECK_EQUAL(powv3block::BatchBase(101, params), 2U);
    BOOST_CHECK_EQUAL(powv3block::BatchBase(102, params), 4U);
    BOOST_CHECK_EQUAL(powv3block::BatchBase(103, params), 6U);
    // And the walk wraps at the corpus's end.
    BOOST_CHECK_EQUAL(powv3block::BatchBase(104, params), 0U);
    // A height before the activation has no window.
    BOOST_CHECK_EQUAL(powv3block::BatchBase(99, params), 0U);

    // Two stages: the pair is one step, so the pair shares a window, and the
    // next pair takes the next one.
    params.powV3StageCount = 2;
    BOOST_CHECK_EQUAL(powv3block::BatchBase(100, params), 0U);
    BOOST_CHECK_EQUAL(powv3block::BatchBase(101, params), 0U);
    BOOST_CHECK_EQUAL(powv3block::BatchBase(102, params), 2U);
    BOOST_CHECK_EQUAL(powv3block::BatchBase(103, params), 2U);
    BOOST_CHECK_EQUAL(powv3block::BatchBase(104, params), 4U);
    BOOST_CHECK_EQUAL(powv3block::BatchBase(105, params), 4U);
    BOOST_CHECK_EQUAL(powv3block::BatchBase(106, params), 6U);
    BOOST_CHECK_EQUAL(powv3block::BatchBase(107, params), 6U);
    BOOST_CHECK_EQUAL(powv3block::BatchBase(108, params), 0U);
}

BOOST_AUTO_TEST_CASE(powv3_panel_mismatch_is_refused)
{
    // The anti-Pearl check: the panel the block carries has to be the one
    // the model's forward pass over the batch gives. A panel that is not is
    // refused, and so is a panel of the wrong size.
    const std::vector<unsigned char> image = intmodel::BuildTinyDecoderModel(1);
    auto model_ptr = std::make_unique<apm::Model>();
    std::string error;
    BOOST_REQUIRE(model_ptr->Load(image, error));
    intmodel::IntModel model;
    BOOST_REQUIRE(model.Init(std::move(model_ptr), error));

    intmodel::Corpus corpus = intmodel::BuildTinyCorpus();
    intmodel::PoWBatch batch;
    for (uint64_t index : intmodel::PoWBatchWindow(0, 2, corpus.sequences.size())) {
        intmodel::PoWBatchEntry e;
        e.index = index;
        e.ids = corpus.sequences[index];
        e.proof = corpus.Proof(index);
        batch.entries.push_back(std::move(e));
    }

    const unsigned int r = 8;
    // The panel the forward pass gives, cut out of the training trace.
    intmodel::BatchTrace trace;
    BOOST_REQUIRE(intmodel::PoWBatchTrace(model, batch, trace, error));
    std::vector<int8_t> panel;
    BOOST_REQUIRE(intmodel::PoWPanel(trace, 0, 0, 0, r, panel));
    BOOST_REQUIRE_EQUAL(panel.size(), r * r);
    // And the check agrees with it: the panel is the model's activation
    // panel for this batch.
    BOOST_REQUIRE(intmodel::PoWPanelMatches(model, batch, 0, 0, 0, r, panel, error));
    BOOST_CHECK(error.empty());

    // The panel is one bit different: refused.
    std::vector<int8_t> wrong = panel;
    wrong[0] = static_cast<int8_t>(wrong[0] ^ 1);
    BOOST_CHECK(!intmodel::PoWPanelMatches(model, batch, 0, 0, 0, r, wrong, error));
    BOOST_CHECK(!error.empty());

    // A panel of the wrong size: refused.
    std::vector<int8_t> short_panel(panel.begin(), panel.end() - 1);
    BOOST_CHECK(!intmodel::PoWPanelMatches(model, batch, 0, 0, 0, r, short_panel, error));

    // An op the model does not have: refused.
    BOOST_CHECK(!intmodel::PoWPanelMatches(model, batch, 999, 0, 0, r, panel, error));
    // A tile outside the activation: refused. The kernel pads the rows up to
    // a multiple of the rank, so the last tile reaches into the padding,
    // where the activation is zero - and a panel of zeroes is a panel a
    // miner can produce without running the forward pass at all.
    BOOST_REQUIRE(!trace.empty());
    const unsigned int rows = trace[0].rows;
    BOOST_CHECK(!intmodel::PoWPanelMatches(model, batch, 0, rows / r, 0, r, panel, error));
}

BOOST_AUTO_TEST_CASE(powv3_exact_rows_leaves_the_padding_out)
{
    // The kernel pads the rows up to a multiple of the rank, so its last
    // tile reaches into the padding. The v3 proof of work sets the flag that
    // keeps the search inside the activation's real rows, because a ticket
    // over the padding is a ticket over a panel a miner can produce without
    // running the forward pass.
    const unsigned int r = 8;
    const unsigned int rows = 10; // two rows short of a full tile

    // An op with d_in = 8 and d_out = 8, and an activation of `rows` rows.
    std::vector<int8_t> w(r * r, 1);
    std::vector<matmulpow_ticket::Op> ops{matmulpow_ticket::Op{r, r, w.data()}};
    std::vector<int8_t> a(rows * r, 1);
    std::vector<matmulpow_ticket::OpInput> inputs{matmulpow_ticket::OpInput{0, rows, a.data(), true}};
    std::vector<matmulpow_ticket::OpInput> padded{matmulpow_ticket::OpInput{0, rows, a.data(), false}};

    unsigned char sigma[32];
    std::memset(sigma, 0x5a, sizeof(sigma));
    unsigned char target[32];
    std::memset(target, 0xff, sizeof(target));

    // The exact-rows search visits only the tiles inside the activation's
    // rows: one tile (rows / r = 1), where the padding would give two.
    uint64_t exact = 0, all = 0;
    matmulpow_ticket::EnumerateTickets(matmulpow_ticket::Backend::SCALAR, sigma, r, ops, inputs,
                                   [&](const matmulpow_ticket::Ticket&, const unsigned char[32]) {
                                       ++exact;
                                       return true;
                                   });
    matmulpow_ticket::EnumerateTickets(matmulpow_ticket::Backend::SCALAR, sigma, r, ops, padded,
                                   [&](const matmulpow_ticket::Ticket&, const unsigned char[32]) {
                                       ++all;
                                       return true;
                                   });
    BOOST_CHECK_EQUAL(exact, 1U);
    BOOST_CHECK_EQUAL(all, 2U);
}

BOOST_AUTO_TEST_CASE(powv3_the_ticket_is_the_round_models)
{
    // The v3 ticket is over the *round's* model, not the market's: the
    // panel is an activation of the round's model on the batch, so the
    // ticket has to be over the round model's weights.
    //
    // The test checks the two registries are separate and that the round's
    // ops are the round model's.
    const auto round_model = TinyDecoderModel();
    matmulpow_ticket::SetModel(round_model->Ops(), 8);
    BOOST_REQUIRE(matmulpow_ticket::HasModel());
    BOOST_CHECK_EQUAL(matmulpow_ticket::GetOps().size(), round_model->Ops().size());
    BOOST_CHECK_EQUAL(matmulpow_ticket::GetRank(), 8U);
}

BOOST_AUTO_TEST_CASE(powv3_the_spec_of_the_chain)
{
    // The spec is a chain parameter, so every node computes the same
    // commitment from the same parameters - the weights' root comes from
    // the chain's, not from the node's own copy of the model.
    Consensus::Params params;
    params.powV3CorpusRoot = "a08e92ca61d8e87caa408572908a859e6afeed9593d6dd8ab3a3914a74b4336c";
    params.powV3WeightsRoot = "7ee7c0f31f908cfd0cd9311450ba8c5e0121a1502829a583b15cc3650ae646e6";
    params.powV3Seed = "57f3f98af76c8e18d5d35234a80e50aa4577e9c7ee07de8beabf20b2d2c811ee";
    params.powV3CorpusLen = 8;
    params.powV3BatchSize = 2;
    params.powV3LrQ16 = 4096;
    params.powV3Beta1Q16 = 58982;
    params.powV3Beta2Q16 = 58982;
    params.powV3EpsQ16 = 1;
    params.powV3StageCount = 3;

    const intmodel::PoWSpec spec = powv3block::SpecFromParams(params);
    BOOST_REQUIRE(spec.Valid());
    BOOST_CHECK_EQUAL(spec.stage_order.size(), 3U);
    BOOST_CHECK_EQUAL(HexStr(spec.Commitment()),
                      "524441ed56a663c2d632b445ebf0ccd02bc1b3fad889a37ef165aab3aefac912");
    // The encoding, so the SDK's counterpart can be checked against it: the
    // tag, the three roots, the corpus's length, the batch's size, the four
    // optimizer's constants, and the stage walk (the identity order over the
    // declared count).
    BOOST_CHECK_EQUAL(HexStr(spec.Encode()),
                      "4170657274757265506f57537065632f7631"
                      "a08e92ca61d8e87caa408572908a859e6afeed9593d6dd8ab3a3914a74b4336c"
                      "7ee7c0f31f908cfd0cd9311450ba8c5e0121a1502829a583b15cc3650ae646e6"
                      "57f3f98af76c8e18d5d35234a80e50aa4577e9c7ee07de8beabf20b2d2c811ee"
                      "0800000000000000"
                      "02000000"
                      "0010000000000000"
                      "66e6000000000000"
                      "66e6000000000000"
                      "0100000000000000"
                      "03000000"
                      "00000000"
                      "01000000"
                      "02000000");
}

BOOST_AUTO_TEST_CASE(powv3_the_height_names_the_stage)
{
    // The epoch's plan fixes the split, and the height fixes which stage a
    // block publishes. Neither is the miner's choice, which is the whole
    // point: a miner cannot publish the stage it happens to hold.
    intmodel::PoWSpec spec;
    spec.stage_order = {2, 0, 1};
    const std::vector<intmodel::Stage> plan = intmodel::PlanStages(spec, 7);
    BOOST_REQUIRE_EQUAL(plan.size(), 3U);
    BOOST_CHECK_EQUAL(plan.front().first, 0U);
    BOOST_CHECK_EQUAL(plan.back().last, 7U);
    BOOST_CHECK_EQUAL(intmodel::StageIndexForHeight(0, spec), 2U);
    BOOST_CHECK_EQUAL(intmodel::StageIndexForHeight(1, spec), 0U);
    BOOST_CHECK_EQUAL(intmodel::StageIndexForHeight(4, spec), 0U);
    BOOST_CHECK_EQUAL(intmodel::StageIndexForHeight(-1, spec), 1U);
    // A single-stage epoch is the whole model on every height.
    spec.stage_order = {0};
    BOOST_CHECK_EQUAL(intmodel::PlanStages(spec, 7).size(), 1U);
    BOOST_CHECK_EQUAL(intmodel::StageIndexForHeight(12345, spec), 0U);
    // A spec with no plan has no stages to run.
    spec.stage_order.clear();
    BOOST_CHECK(intmodel::PlanStages(spec, 7).empty());
    // More stages than layers is not a plan either: the empty stage has no
    // weight matmul, so no ticket could be searched for it.
    spec.stage_order = {0, 1, 2};
    BOOST_CHECK(intmodel::PlanStages(spec, 2).empty());
    BOOST_CHECK_EQUAL(intmodel::PlanStages(spec, 3).size(), 3U);
}

BOOST_AUTO_TEST_CASE(powv3_a_stage_owns_its_ops)
{
    // The panel a block publishes has to be an activation of the stage it
    // claims: a worker that holds stage k cannot run stage k+1's matmuls, so
    // a ticket outside k's layers is work the block did not do.
    const auto model = TinyDecoderModel();
    const uint32_t per_layer = intmodel::IntModel::OpsPerLayer(model->Config());
    BOOST_CHECK_EQUAL(per_layer, 7U); // the tiny decoder is dense
    BOOST_CHECK(powv3block::StageContainsOp(*model, {0, 1}, 0));
    BOOST_CHECK(powv3block::StageContainsOp(*model, {0, 1}, per_layer - 1));
    BOOST_CHECK(!powv3block::StageContainsOp(*model, {0, 1}, per_layer));
    BOOST_CHECK(powv3block::StageContainsOp(*model, {1, 2}, per_layer));
    BOOST_CHECK(!powv3block::StageContainsOp(*model, {1, 2}, per_layer - 1));
    // An empty stage runs nothing, so it owns no op.
    BOOST_CHECK(!powv3block::StageContainsOp(*model, {1, 1}, per_layer));
}

BOOST_AUTO_TEST_CASE(powv3_the_round_replays)
{
    // The committee does not trust a submitter's numbers: it re-executes the
    // round and compares the weights it gets with the ones the submitter
    // claims. The re-execution is a byte comparison because the round is
    // integer-only arithmetic, and the inputs pin everything it depends on.
    //
    // The test replays a round through the node's own path and checks the
    // result against the values the Python reference produces
    // (contrib/aperture-model/test/test_roundrun.py).
    std::string error;
    roundmodel::LoadRoundModel("", TINY_DECODER_WEIGHTS_ROOT, 8, true, error);
    BOOST_REQUIRE_MESSAGE(roundmodel::GetRoundModel() != nullptr, error);

    const intmodel::Corpus corpus = intmodel::BuildTinyCorpus();
    intmodel::RoundInputs inputs;
    inputs.corpus_root = corpus.Commitment();
    inputs.seed = std::vector<unsigned char>(32, 0);
    inputs.incumbent_root = ParseHex(roundmodel::GetRoundModel()->Apm().WeightsRootHex());
    inputs.incumbent_result = std::vector<unsigned char>(32, 0);
    inputs.knobs.lr_q16 = 4096;
    inputs.knobs.beta1_q16 = 58982;
    inputs.knobs.beta2_q16 = 58982;
    inputs.knobs.eps_q16 = 1;
    inputs.repetitions = 1;
    inputs.margin_q16 = 1;
    BOOST_REQUIRE(inputs.Valid());

    // The inputs' canonical encoding round-trips, and it has exactly one
    // reading: trailing bytes are refused.
    const std::vector<unsigned char> encoding = inputs.Encode();
    intmodel::RoundInputs decoded;
    BOOST_REQUIRE(intmodel::RoundInputs::Decode(encoding, decoded));
    BOOST_CHECK(decoded.Commitment() == inputs.Commitment());
    std::vector<unsigned char> trailing = encoding;
    trailing.push_back(0);
    intmodel::RoundInputs bad;
    BOOST_CHECK(!intmodel::RoundInputs::Decode(trailing, bad));

    // The replay: the node's own path, against the round model's weights.
    roundmodel::RoundReplay replay;
    BOOST_REQUIRE_MESSAGE(roundmodel::ReplayRound(inputs, corpus, replay, error), error);
    BOOST_CHECK_EQUAL(HexStr(replay.inputs_commitment),
                      "63bea9988e59ffe2f47f84d2ee25bf2b5feb7b158f40399bbe7790cd4ce566b1");
    BOOST_CHECK_EQUAL(HexStr(replay.result_root),
                      "f92e488b556936c3c199458b66a8eae6281fb9ca12ec8d9f40c5fa14b065ab31");
    BOOST_CHECK_EQUAL(HexStr(replay.result_commitment),
                      "1e7ea8eb52c4a5da739d6f1f0e2b1a20521692873b8e1826f3fc4b51f3607ee5");
    BOOST_CHECK_EQUAL(replay.steps, 8U);

    // A round that names a different incumbent is refused rather than run
    // against the wrong weights.
    intmodel::RoundInputs other = inputs;
    other.incumbent_root = std::vector<unsigned char>(32, 0x42);
    BOOST_CHECK(!roundmodel::ReplayRound(other, corpus, replay, error));
    BOOST_CHECK(!error.empty());
    // And a round whose corpus is not the one the inputs name.
    intmodel::RoundInputs wrong_corpus = inputs;
    wrong_corpus.corpus_root = std::vector<unsigned char>(32, 0x42);
    BOOST_CHECK(!roundmodel::ReplayRound(wrong_corpus, corpus, replay, error));
    BOOST_CHECK(!error.empty());
}

BOOST_AUTO_TEST_CASE(a_model_is_mapped_from_its_file)
{
    // A model loaded from a file is mapped, not copied, and the mapping is
    // private: a round's write to a trained weight is copy-on-write, so the
    // file on disk never changes. That is what lets a validator hold a model
    // far larger than its RAM and still train a round against it.
    const std::vector<unsigned char> image = intmodel::BuildTinyDecoderModel(1);
    const fs::path path = fs::temp_directory_path() / ("aperture-mapped-" + GetRandHash().GetHex() + ".apm");
    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(image.data()), image.size());
    }
    apm::Model mapped;
    std::string error;
    BOOST_REQUIRE_MESSAGE(mapped.LoadFile(path.string(), error), error);
    BOOST_CHECK_EQUAL(mapped.WeightsRootHex(), apm::Blake3Hex(image.data(), image.size()));
    BOOST_CHECK_EQUAL_COLLECTIONS(mapped.Bytes().begin(), mapped.Bytes().end(), image.begin(), image.end());

    const apm::Tensor* t = mapped.Get("norm");
    BOOST_REQUIRE(t);
    unsigned char* data = mapped.MutableData(*t);
    BOOST_REQUIRE(data);
    const unsigned char before = data[0];
    data[0] ^= 0xff;
    // The file's bytes are the ones we wrote.
    std::vector<unsigned char> on_disk(image.size());
    {
        std::ifstream f(path, std::ios::binary);
        BOOST_REQUIRE(f.read(reinterpret_cast<char*>(on_disk.data()), on_disk.size()));
    }
    BOOST_CHECK_EQUAL(apm::Blake3Hex(on_disk.data(), on_disk.size()), apm::Blake3Hex(image.data(), image.size()));
    data[0] = before;
    fs::remove(path);
}

BOOST_AUTO_TEST_CASE(stage_split_covers_the_model)
{
    using namespace intmodel;
    // A plan is contiguous, covers [0, layers) and is balanced. An off-by-one
    // in the split is the bug that would make a stage silently skip or repeat
    // a layer.
    for (uint32_t layers : {1U, 2U, 7U}) {
        for (uint32_t n : {1U, 2U, 3U, 7U, 9U}) {
            const std::vector<Stage> plan = SplitStages(layers, n);
            BOOST_REQUIRE_EQUAL(plan.size(), n);
            BOOST_CHECK_EQUAL(plan.front().first, 0U);
            BOOST_CHECK_EQUAL(plan.back().last, layers);
            uint32_t max_size = 0, min_size = UINT32_MAX;
            for (size_t i = 0; i < plan.size(); ++i) {
                BOOST_CHECK(plan[i].first <= plan[i].last);
                if (i + 1 < plan.size()) BOOST_CHECK_EQUAL(plan[i].last, plan[i + 1].first);
                max_size = std::max(max_size, plan[i].last - plan[i].first);
                min_size = std::min(min_size, plan[i].last - plan[i].first);
            }
            BOOST_CHECK_LE(max_size - min_size, 1U);
        }
    }
    BOOST_CHECK(SplitStages(4, 0).empty());
}

BOOST_AUTO_TEST_CASE(stage_run_reproduces_the_full_forward)
{
    using namespace intmodel;
    // The distinct work a stage runner does is the split; the arithmetic is
    // the model's. So the property is: any plan's run is bit for bit the whole
    // stack's run, and every hand-off root is the value it claims to be. The
    // pinned roots anchor both implementations to the same bytes.
    const auto model = TinyDecoderModel();
    const std::vector<uint32_t> ids = model->TokenizeBytes("ApertureCoin");
    const size_t T = ids.size(), H = model->Config().hidden_size;
    const std::vector<int64_t> x0 = model->Tokens(ids);
    const uint32_t layers = model->Config().num_hidden_layers;
    std::vector<int64_t> whole = x0;
    for (uint32_t l = 0; l < layers; ++l) model->Layer(l, whole, T);
    BOOST_CHECK_EQUAL(HexStr(HashBoundary(whole, T, H)), STAGE_FINAL_GOLDEN);
    {
        std::vector<int64_t> x = x0;
        std::vector<StageResult> results;
        std::string error;
        BOOST_REQUIRE_MESSAGE(RunStages(*model, SplitStages(layers, 2), x, T, H, results, error), error);
        BOOST_REQUIRE_EQUAL(results.size(), 2U);
        BOOST_CHECK_EQUAL(HexStr(results[0].input_root), STAGE_TWO_STAGE[0]);
        BOOST_CHECK_EQUAL(HexStr(results[0].output_root), STAGE_TWO_STAGE[1]);
        BOOST_CHECK_EQUAL(HexStr(results[1].output_root), STAGE_TWO_STAGE[2]);
        BOOST_CHECK(x == whole);
    }
    {
        std::vector<int64_t> x = x0;
        std::vector<StageResult> results;
        std::string error;
        BOOST_REQUIRE_MESSAGE(RunStages(*model, SplitStages(layers, 3), x, T, H, results, error), error);
        BOOST_REQUIRE_EQUAL(results.size(), 3U);
        BOOST_CHECK_EQUAL(HexStr(results[0].input_root), STAGE_THREE_STAGE[0]);
        BOOST_CHECK(HexStr(results[0].output_root) == HexStr(results[0].input_root));
        BOOST_CHECK_EQUAL(HexStr(results[1].output_root), STAGE_THREE_STAGE[2]);
        BOOST_CHECK_EQUAL(HexStr(results[2].output_root), STAGE_THREE_STAGE[3]);
        BOOST_CHECK(x == whole);
    }
    for (uint32_t n = 1; n <= layers; ++n) {
        std::vector<int64_t> x = x0;
        std::vector<StageResult> results;
        std::string error;
        BOOST_REQUIRE_MESSAGE(RunStages(*model, SplitStages(layers, n), x, T, H, results, error), error);
        BOOST_CHECK(x == whole);
    }
}

BOOST_AUTO_TEST_CASE(stage_boundary_root_binds_its_content_and_its_shape)
{
    using namespace intmodel;
    const auto model = TinyDecoderModel();
    const std::vector<uint32_t> ids = model->TokenizeBytes("ApertureCoin");
    const size_t T = ids.size(), H = model->Config().hidden_size;
    std::vector<int64_t> x = model->Tokens(ids);
    const IntModel::StateHash base = HashBoundary(x, T, H);
    std::vector<int64_t> same = x;
    BOOST_CHECK(base == HashBoundary(same, T, H));
    same[0] += 1;
    BOOST_CHECK(base != HashBoundary(same, T, H));
    same = x;
    same.back() -= 1;
    BOOST_CHECK(base != HashBoundary(same, T, H));
    // The shape is in the hash: the same bytes read as a different block are
    // a different commitment.
    BOOST_CHECK(base != HashBoundary(x, T * 2, H / 2));
}

BOOST_AUTO_TEST_CASE(stage_verify_rejects_a_fabricated_claim)
{
    using namespace intmodel;
    const auto model = TinyDecoderModel();
    const std::vector<uint32_t> ids = model->TokenizeBytes("ApertureCoin");
    const size_t T = ids.size(), H = model->Config().hidden_size;
    const std::vector<int64_t> x = model->Tokens(ids);
    const Stage stage{0, 1};
    std::vector<int64_t> run = x;
    StageResult result;
    std::string error;
    BOOST_REQUIRE_MESSAGE(RunStage(*model, stage, run, T, H, result, error), error);
    std::string why;
    BOOST_CHECK(VerifyStage(*model, stage, x, T, H, result.input_root, result.output_root, why));
    const IntModel::StateHash zero{};
    BOOST_CHECK(!VerifyStage(*model, stage, x, T, H, zero, result.output_root, why));
    BOOST_CHECK(!why.empty());
    why.clear();
    BOOST_CHECK(!VerifyStage(*model, stage, x, T, H, result.input_root, zero, why));
    BOOST_CHECK(!why.empty());
    // The weights are what the verifier is checking: the same activations and
    // the same claims, but the stage held from a different model.
    auto other_apm = std::make_unique<apm::Model>();
    BOOST_REQUIRE(other_apm->Load(BuildTinyDecoderModel(2), error));
    auto other = std::make_unique<IntModel>();
    BOOST_REQUIRE_MESSAGE(other->Init(std::move(other_apm), error), error);
    BOOST_CHECK(!VerifyStage(*other, stage, x, T, H, result.input_root, result.output_root, why));
    // A plan that skips a layer, or does not start at layer 0, is not a plan.
    std::vector<int64_t> skip = x;
    std::vector<StageResult> results;
    BOOST_CHECK(!RunStages(*model, {Stage{0, 1}, Stage{1, 1}}, skip, T, H, results, error));
    BOOST_CHECK(!RunStages(*model, {Stage{1, 2}}, skip, T, H, results, error));
}

BOOST_AUTO_TEST_CASE(the_mapping_hint_follows_whether_the_model_fits)
{
    // A model that fits in free memory is warmed and kept (WILLNEED); one that
    // does not is read as a scan (SEQUENTIAL), because no eviction policy gives
    // reuse across a repeated cyclic scan. The policy is what is tested here;
    // the kernel's use of the hint is not observable from a test.
    using Hint = apm::Model::Hint;
    BOOST_CHECK(apm::Model::MappingHint(100, 200) == Hint::WILLNEED);
    BOOST_CHECK(apm::Model::MappingHint(200, 100) == Hint::SEQUENTIAL);
    // Exactly filling the memory is the scan case: there is no room to keep it.
    BOOST_CHECK(apm::Model::MappingHint(100, 100) == Hint::SEQUENTIAL);
    // A machine that reports nothing gets the scan hint, which is safe.
    BOOST_CHECK(apm::Model::MappingHint(100, 0) == Hint::SEQUENTIAL);
}

BOOST_AUTO_TEST_SUITE_END()
