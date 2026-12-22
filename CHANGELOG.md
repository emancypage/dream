# Changelog

## [0.4.0](https://github.com/emancypage/dream/compare/v0.3.0...v0.4.0) (2026-12-22)


### Features

* accept a server encoder and excluded sources for chunk recall ([36b66f3](https://github.com/emancypage/dream/commit/36b66f30d846ff320de6b84e62449e22d370a4f3))
* add opt-in hybrid memory recall with calibrated reranking ([649247a](https://github.com/emancypage/dream/commit/649247a92de4faf698b0fd29e511d45fd4832515))
* add opt-in hybrid memory recall with calibrated reranking ([7c44b31](https://github.com/emancypage/dream/commit/7c44b31679b767e377ccd4abc00f6d64a96b5ff7))
* keep listed sources and duplicate vectors out of chunk recall ([68b59a2](https://github.com/emancypage/dream/commit/68b59a2268053922936f9669b39f9f95c22070db))
* use an embedding server for chunk recall ([f240f41](https://github.com/emancypage/dream/commit/f240f418c5293599bb72204235ae29875ec45849))
* use an embedding server for chunk recall ([4ec1cd7](https://github.com/emancypage/dream/commit/4ec1cd73dedd550e6982db8dc96b445e9df5fd82))


### Bug Fixes

* build the session-start character context from one snapshot ([cf992ed](https://github.com/emancypage/dream/commit/cf992ed75d81443ef9fe3e68852fb64be82ea73b))
* keep the session-start hook within its timeout ([1d888a0](https://github.com/emancypage/dream/commit/1d888a0d35aa53991970c5a36eb979ce3abf3290))
* leave memory recall to the first prompt ([804ac0f](https://github.com/emancypage/dream/commit/804ac0f1f0f56a1a8032aba296a48465028417ae))
* leave memory recall to the first prompt ([56dba0c](https://github.com/emancypage/dream/commit/56dba0c44fd9f34c20ee3282816cc5a6e05a12a0))
* look up character records by id instead of reading the whole table ([d375cb1](https://github.com/emancypage/dream/commit/d375cb1056aead41c33b711a20b1bd2473f7cb12))
* send the embedding server only chunks and short questions ([6c05ee9](https://github.com/emancypage/dream/commit/6c05ee9cd175bfa35214a0ca49076f285e2ef76c))

## [0.3.0](https://github.com/emancypage/dream/compare/v0.2.0...v0.3.0) (2026-12-12)


### Features

* evaluate delivered recall facts and agent query behavior ([f9589ec](https://github.com/emancypage/dream/commit/f9589ec8c23acd58b4026fcf3a3a461c233960e0))
* evaluate delivered recall facts and agent query behavior ([c692ae7](https://github.com/emancypage/dream/commit/c692ae7eccd3efe4e1906bb3f7882cbb674838f4))
* skip sessions that fail distill on two nights ([4c554ef](https://github.com/emancypage/dream/commit/4c554efa0240d50d8e48c988c37ff9764b8aa087))
* skip sessions that fail distill on two nights ([f417cae](https://github.com/emancypage/dream/commit/f417cae4fe06a3f199f0280ba0de78c76e686c32))


### Bug Fixes

* leave retention-excluded sessions out of the distill skip count ([9de1898](https://github.com/emancypage/dream/commit/9de18985207e0fa6f5312a75bafc7dcbcb897a97))
* let --retry-skipped reach sessions skipped in --refresh runs ([528d529](https://github.com/emancypage/dream/commit/528d529e8c4344a0ef14c4b356695d64b1abfde9))
* render distilled memories as readable notes and guide agents to query in English ([0c7ff2c](https://github.com/emancypage/dream/commit/0c7ff2c288c86e62c5b8bcb7dab4b3151a2bc06e))
* render distilled recall as notes and guide agents to query in English ([c5b8859](https://github.com/emancypage/dream/commit/c5b885918bcb223b6b8c21c53a1d3f9f86799c76))

## [0.2.0](https://github.com/emancypage/dream/compare/v0.1.1...v0.2.0) (2026-11-22)


### Features

* unattended operation, phase 1: memory delegate and provider fixes ([bb5257f](https://github.com/emancypage/dream/commit/bb5257f57b405ee4a2165643fb1907f910970901))

## [0.1.1](https://github.com/emancypage/dream/compare/v0.1.0...v0.1.1) (2026-11-21)


### Bug Fixes

* run Dream release PR tests automatically ([8e67bf1](https://github.com/emancypage/dream/commit/8e67bf11a59dbcefa7b805b6b067e2d1ef402b1e))
* show release PR test results in GitHub checks ([000e064](https://github.com/emancypage/dream/commit/000e064660bf0300d1f214c01c47bbba3857a91e))

## 0.1.0 (2026-11-21)


### Features

* add character constitution and host contracts ([892448a](https://github.com/emancypage/dream/commit/892448a733b256467b01c2717fe5ed2123bc3227))
* add Codex review stage contract ([f41ae19](https://github.com/emancypage/dream/commit/f41ae190033fdbdaf854456afb7d7057ca6f1b47))
* add dream recall command for agent-side memory queries ([5891710](https://github.com/emancypage/dream/commit/58917108e49689dc25307a6ad83bcbbacb381201))
* add Dream Review and runtime controls ([d28117d](https://github.com/emancypage/dream/commit/d28117d8dbedd1a2f18648d4844b77370b3f0e31))
* add Dream review panel and runtime controls ([480092d](https://github.com/emancypage/dream/commit/480092df0f1032bf50148c919e704a1d6ca3746d))
* add local embedder adapter and dense recall candidates ([6b7a3b6](https://github.com/emancypage/dream/commit/6b7a3b66fbcf8fa20676292f6171922d68ef7f05))
* add OpenAI-compatible provider for local model servers ([2b1b919](https://github.com/emancypage/dream/commit/2b1b91907b1e696bb40f6fee36f6cd24472102cf))
* build private per-language recall eval fixtures ([650602d](https://github.com/emancypage/dream/commit/650602dfd0ab20562d64afa0de51a2a8ae67dc5a))
* curate Dream suggestions through Codex ([b0d0ade](https://github.com/emancypage/dream/commit/b0d0adeb200edfe6d1e2d151384b8dc8c128747c))
* deploy character context with retention and nightly commands ([3319967](https://github.com/emancypage/dream/commit/33199676f3049ad050772b7c1c6f33b388600c92))
* evaluate character context against fixed probes ([ba3b2e2](https://github.com/emancypage/dream/commit/ba3b2e2d19535bc635e52e116e71efc8dd2ad568))
* expose read-only recall through a stdio MCP server ([6d5fae0](https://github.com/emancypage/dream/commit/6d5fae084c5d2188a8f24d713b7bc04f141cb3ae))
* forget listed sessions through the retention policy ([28149b5](https://github.com/emancypage/dream/commit/28149b508195594507b1c732c4ec65558b3f981a))
* forget listed sessions through the retention policy ([7718cad](https://github.com/emancypage/dream/commit/7718cadfa452eb52d7e3edf89e8f3158379ad1e3))
* generate character preference pairs ([27a840a](https://github.com/emancypage/dream/commit/27a840a954e49bdb1d0c4b1a2f9b4cb2fffcd220))
* harvest recall usage for ranking ties and the staleness audit ([cf1a486](https://github.com/emancypage/dream/commit/cf1a4862dd8ab1b6e702e68273969878311409e0))
* ingest Open Code sqlite sessions ([4232b57](https://github.com/emancypage/dream/commit/4232b570330ae8b8cfb4c88953d7ae408c535919))
* initialize standalone dream repository ([5c4a373](https://github.com/emancypage/dream/commit/5c4a373cd53881a076b34fa80dedece2a9e7d27f))
* judge and review character pairs ([0eeaf46](https://github.com/emancypage/dream/commit/0eeaf465b7b364d06cfb2a01a131b8504a2150a7))
* link the Dream skill for Claude Code in install.sh ([bc18b13](https://github.com/emancypage/dream/commit/bc18b130407071ea2ecd2c7b28e46fb057e09b6a))
* make Dream recall sandbox-safe ([21c18cb](https://github.com/emancypage/dream/commit/21c18cb6a33a14a7c7d9010b523ffce67d03877b))
* prepare dream for private GitHub release ([682f0dd](https://github.com/emancypage/dream/commit/682f0ddf97ead3390edb01578fb77ae246c761c5))
* subset consolidation with patch suggestions and a weekly audit ([fa66ba3](https://github.com/emancypage/dream/commit/fa66ba3c659c505bd52ca1451fb3feb74f78e568))
* use Codex curation in nightly Dream ([d27aa2d](https://github.com/emancypage/dream/commit/d27aa2dcba1fd557c3a6249faccfcbee3f0b0f5c))
* version Dream and publish releases from reviewed changelogs ([c052eff](https://github.com/emancypage/dream/commit/c052eff8270b52554ca5baee9d4ac07c1f2a2677))
* version Dream and publish releases from reviewed changelogs ([7e2b56c](https://github.com/emancypage/dream/commit/7e2b56c179e55bf5bdf67f99836c3429dcd09d65))
* wire dense candidates into subset consolidation and apply calibrations ([57553bb](https://github.com/emancypage/dream/commit/57553bbc07aef0f15d169b6191fdc5cfd2886037))


### Bug Fixes

* allow Codex app-server in isolated workdir ([07c65f6](https://github.com/emancypage/dream/commit/07c65f63d87da38be500158c05230c28287b14d5))
* bind character review to immutable source evidence ([47d8430](https://github.com/emancypage/dream/commit/47d84303d77087e703f824e910706606cc9a2962))
* bound Codex curation prompts ([71515bd](https://github.com/emancypage/dream/commit/71515bd8537a4beeb0594de5058124b3831c58de))
* bound embedder wall time and invalidate stale calibrations ([e63e848](https://github.com/emancypage/dream/commit/e63e848e241d47e1c73dcd0028ecd1619d8aab3b))
* bound openai-compatible calls by one deadline and key distillations by route ([e36dc9a](https://github.com/emancypage/dream/commit/e36dc9a5f9f02885c7456fd7f7645bd40cf45ec1))
* bound the dense scan and embed same-night documents ([a638b9c](https://github.com/emancypage/dream/commit/a638b9cabf66d16ffdbd0545e7ddc13cdba3e704))
* calibrate with the configured recall settings ([61f02f3](https://github.com/emancypage/dream/commit/61f02f3888983b820af53c68791e17cfa8ea7de1))
* check pending patch spans and previews against the retention policy ([98a7de9](https://github.com/emancypage/dream/commit/98a7de9d748c051e4376a218b0e4f1bbf085c5e7))
* close character protection and provenance gaps ([7bad6ca](https://github.com/emancypage/dream/commit/7bad6cab852ebb9e5c3c766eb45d8133150cb0b4))
* compare the distill model override on refresh ([11acd7a](https://github.com/emancypage/dream/commit/11acd7a3aeb0aff819ea998e22fe5ade6c9a5c55))
* constrain character context and retry Claude refusals ([aa18461](https://github.com/emancypage/dream/commit/aa18461ff1c9b33aff7f6cc1d447758cb5e68090))
* copy eval fixture rows from the recall index and key them as relevant ([40170b3](https://github.com/emancypage/dream/commit/40170b3703e02121a8169f88fd9f0559850d0920))
* count blocks cut before their excerpt as undelivered and scrub quoted keys ([11db225](https://github.com/emancypage/dream/commit/11db225b015fd7405292f9908614ba0b84bcebe6))
* count recall usage from delivered blocks only ([20fcec1](https://github.com/emancypage/dream/commit/20fcec1fbedb5f612095bfb9f877f7ce842d1aec))
* detect active Codex Memories safely ([1a59de7](https://github.com/emancypage/dream/commit/1a59de7b8178025b8bc18ea3e88e229e88cf11c6))
* document and extend Codex hook timeout ([8482bf4](https://github.com/emancypage/dream/commit/8482bf4db892637b674709f5d3c3a4e769d6b29c))
* emit valid Codex hook output ([a1e3a7c](https://github.com/emancypage/dream/commit/a1e3a7c18a151ec143b2c93a17774b6fe202eba3))
* filter raw character data and retry expansion work ([658a0c5](https://github.com/emancypage/dream/commit/658a0c586f1fa635db4127021329784e99f97bda))
* filter requested kinds before the dense candidate limit ([3601b44](https://github.com/emancypage/dream/commit/3601b44768927b292568d843b3b070716bc9401c))
* filter requested kinds inside the full-text candidate query ([185681e](https://github.com/emancypage/dream/commit/185681ea7ec90f88f268bdcc108cea3b43cb2bd9))
* group curation and apply targeted index updates ([b7593bd](https://github.com/emancypage/dream/commit/b7593bdeefcbf719ee5aa55521dba27b0beee151))
* guard character destinations and provider auth ([da74766](https://github.com/emancypage/dream/commit/da747666414c24ca6c5e117f37eab6976e512548))
* guard Codex Memories config reads ([19c0258](https://github.com/emancypage/dream/commit/19c0258cd754bb895e9caf79229c37eeb2fc7383))
* guard patch deletions, retention on find and subset base hashes ([fc9141e](https://github.com/emancypage/dream/commit/fc9141ed831985c9314da630298cad7611ccfc0f))
* harden Codex curation writes ([e96d8a0](https://github.com/emancypage/dream/commit/e96d8a0e584c8e20ec6328e86a76e696f6aa97e4))
* harden eval-build errors and calibrate on a copy ([372d258](https://github.com/emancypage/dream/commit/372d25833ad32b19748d229e67e8350fa91bd565))
* harden openai-compatible provider refresh, preflight and limits ([7735ab5](https://github.com/emancypage/dream/commit/7735ab55391a9875b8514d7258b5c129d6536a8d))
* harden preflight mcp status and correct recall docs ([a29f8b2](https://github.com/emancypage/dream/commit/a29f8b253f9c799a7bc35f9f77272e17209cb69c))
* harden the mcp server loop, inputs and diagnostics ([03224ba](https://github.com/emancypage/dream/commit/03224ba8645009355a3d143334d4eea3e92c310c))
* keep character file deployment database-read-only ([99a11a9](https://github.com/emancypage/dream/commit/99a11a9daaf417f75aa29cbe24ee591599ffdaa1))
* keep dream recall to approved memory by default and harden output ([a5e02ae](https://github.com/emancypage/dream/commit/a5e02ae3b23d0d4cd2860bd2c2620e73c2d3be8f))
* keep per-call provenance for weekly audit chunks ([4525576](https://github.com/emancypage/dream/commit/45255763785e042c58935c26c04d672f858195ac))
* keep retention-excluded rows out of the session-start recent pool ([a576cf0](https://github.com/emancypage/dream/commit/a576cf08baee813c79b5e8e6323f22c76cede784))
* keep the dense scan deadline live while fetching and log timeouts ([28a0767](https://github.com/emancypage/dream/commit/28a07676ac091d5cb3208f76d5c47115c04127be))
* keep usage tie-breaks under the embedder and refresh seen markers ([5a6ce91](https://github.com/emancypage/dream/commit/5a6ce91f237b9aa16dec38d6cf9361ed332c2973))
* make curation schema strict-output compatible ([1adfa54](https://github.com/emancypage/dream/commit/1adfa545edea3ddf7ef34dc3dbef8f3139eb4b22))
* make embedder calibration precise and fast ([2ed2d88](https://github.com/emancypage/dream/commit/2ed2d8889515b4d398e22a0d27f00bf293f34c40))
* make mcp install and uninstall fail loudly and preserve configs ([3eb305a](https://github.com/emancypage/dream/commit/3eb305a4a85f2130d82e3862cb71a2b9e419da39))
* make usage harvest exactly-once and bound audit chunks ([6acb6f3](https://github.com/emancypage/dream/commit/6acb6f371417043ae026304d630c07870f377fac))
* neutralise forged recall headers after normalisation ([164d97f](https://github.com/emancypage/dream/commit/164d97f8ebcd5fc03bd8eeca3605d98d1f63ce17))
* open curation snapshots safely read-only ([6540e5f](https://github.com/emancypage/dream/commit/6540e5fe81455c7ea00140bc398be5f5a4bfa2a7))
* patch CRLF memory files and rank every subset query ([62d9f08](https://github.com/emancypage/dream/commit/62d9f08b3b64aa9f4ba3efd1932f1ad57528514d))
* preserve character evidence and invalidate excluded artifacts ([f31b512](https://github.com/emancypage/dream/commit/f31b512c37a49afd165a889b32b7942a0856252d))
* rank usage after trust in adapter tie-breaks ([b99a3a4](https://github.com/emancypage/dream/commit/b99a3a4fa19a41d5570dc8b1a18a9d8365036534))
* record explicit --config and --db in MCP entries and guard Claude uninstall ([7873cc7](https://github.com/emancypage/dream/commit/7873cc7a416569e19d6700c476219738315b8585))
* refresh local distillations when the provider model changes ([67748c1](https://github.com/emancypage/dream/commit/67748c1d1d42634eaddf143bb612c8461d5d1a53))
* refuse malformed API keys before building the Bearer header ([f4177e2](https://github.com/emancypage/dream/commit/f4177e291f1cafb1a4c6f80e643a8a2780cbb05a))
* reject bare url separators and provider type changes on refresh ([e561be1](https://github.com/emancypage/dream/commit/e561be19dda4a66cd0cd8b5702ba358138215765))
* render agent recall blocks once and reuse with_adapters ([bdb047d](https://github.com/emancypage/dream/commit/bdb047de93c3bb99c5c0276f9022d437a428cddc))
* report the weekly audit apart from nightly consolidation in status ([f774d97](https://github.com/emancypage/dream/commit/f774d9724c24a4b7312e391de9cf664463f9ad95))
* restrict Character backups to the nightly pipeline ([fa94a79](https://github.com/emancypage/dream/commit/fa94a79b287a0591c8805708bff1a2e6fb01b6db))
* restrict Character backups to the nightly pipeline ([d9ca1b1](https://github.com/emancypage/dream/commit/d9ca1b104103aafd98ad795b3e6d60ac87830dd2))
* retry Codex model capacity errors during distillation ([dffcd36](https://github.com/emancypage/dream/commit/dffcd3638cc4a75c83359b44777222f885f13b89))
* retry Codex model capacity errors during distillation ([852c94f](https://github.com/emancypage/dream/commit/852c94f1e001bb5a4f1666269eeb95ba48cd87d3))
* retry invalid character extractions with precise feedback ([ee2075f](https://github.com/emancypage/dream/commit/ee2075f5c022e60ab28844663ad691c9031adf2c))
* retry invalid character extractions with precise feedback ([0730ada](https://github.com/emancypage/dream/commit/0730ada105755d147e91d330e3c407f8510d13b9))
* score recall eval and calibration on delivered context ([a5f3603](https://github.com/emancypage/dream/commit/a5f360304e7d54944a3c07ff5341f690f2ebf52e))
* scrub bare provider tokens before recall text leaves the process ([90c0a18](https://github.com/emancypage/dream/commit/90c0a1891f57ee880205be5d3cad1f575b1d87c2))
* show subset files whole and append to any file the model did not see ([86cd13c](https://github.com/emancypage/dream/commit/86cd13c6a18de0a84e40e79ecddd1ebe70a725f8))
* snapshot character tables once per run and rotate backups ([366aa70](https://github.com/emancypage/dream/commit/366aa70bd12fde286868b722288fa549853d7ed7))
* snapshot character tables once per run and rotate backups ([bc01c83](https://github.com/emancypage/dream/commit/bc01c83de9c4c7b6b9d1e73dd26aca1844782477))
* stop character extraction failing on tool messages and thin context ([e4e5f94](https://github.com/emancypage/dream/commit/e4e5f94658a182e49ddb6e3c15eeeae89df80be3))
* stop redacting kebab-case names that look like sk-proj keys ([7ec35ce](https://github.com/emancypage/dream/commit/7ec35ce6142d72905e2aa3c638d849dff1315c0c))
* sync the recall index before embedding after curation ([47e7c17](https://github.com/emancypage/dream/commit/47e7c174bf57708fa0c0a56b7d6817face25a435))
* tidy mcp busy detection and installer encoding ([a703031](https://github.com/emancypage/dream/commit/a703031aade7ef04709a3c84c68d7308b52105eb))
* tighten adapter defaults and abort in-flight embedder connects ([94f61b4](https://github.com/emancypage/dream/commit/94f61b43a30aa8cd475c13b7931635a62b36cce5))
* tighten Codex Memories state checks ([e2f77c4](https://github.com/emancypage/dream/commit/e2f77c44c827d2aa403fe72068e4cd7e88edbd14))
* track curation state across one target ([21e25f8](https://github.com/emancypage/dream/commit/21e25f8b6b3b9c3cca14912cc941ad1478f6b96d))


### Performance Improvements

* bound lexical recall work and document the recall upgrade ([d33394b](https://github.com/emancypage/dream/commit/d33394b9b37514ae19595f6f96b7b27b5013831d))
* render each calibration query once and bound the dense eligibility chunk ([049c790](https://github.com/emancypage/dream/commit/049c790b33bf8436917b960245dec9fb401737d5))
* scrub recall candidates lazily and scale latency budgets on CI ([0d2ff74](https://github.com/emancypage/dream/commit/0d2ff746fce6dbb722434e0dfb81d9600e2548b8))

## 0.0.0 (development baseline)

Dream used an unversioned checkout before its first public release.
