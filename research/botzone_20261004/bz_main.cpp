// Task-isolated native Botzone entry point. Original submissions remain unchanged.
#include <sys/resource.h>
#include <cstdlib>
int main(int argc, char** argv) {
  try {
    const auto started = std::chrono::steady_clock::now();
    const double wrapperElapsed = argc>4 ? std::stod(argv[4]) : 0.0;
    auto elapsed = [&]() { return wrapperElapsed + std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count(); };
    std::string line; if(!std::getline(std::cin,line)) return 1;
    auto input=nlohmann::json::parse(line);
    const auto& requests=input.at("requests"); const auto& responses=input.at("responses");
    if(requests.size()!=responses.size()+1) throw StringError("Invalid turn count");
    Board::initHash(); VCFsolver::init();
    Board board(15,15); Rules rules(Rules::BASICRULE_FREESTYLE,Rules::VCNRULE_NOVC,false,0);
    BoardHistory history(board,P_BLACK,rules); Player player=P_BLACK;
    size_t applied=0;
    auto apply=[&](const nlohmann::json& move,bool sentinelAllowed) {
      int x=move.at("x"),y=move.at("y");
      if(x==-1&&y==-1&&sentinelAllowed) return;
      if(x<0||x>=15||y<0||y>=15) throw StringError("Invalid coordinates");
      if(history.isGameFinished) throw StringError("Move after terminal");
      Loc loc=Location::getLoc(x,y,15);
      if(!history.isLegal(board,loc,player)) throw StringError("Illegal history");
      history.makeBoardMoveAssumeLegal(board,loc,player); player=getOpp(player);applied++;
    };
    for(size_t i=0;i<requests.size();i++) { apply(requests[i],i==0);if(i<responses.size())apply(responses[i],false); }
    if(history.isGameFinished||applied==225)throw StringError("Terminal position has no requested move");
    const std::string path=argc>1?argv[1]:"data/gen30.bin";
    const std::string hash=argc>2?argv[2]:"1c135fddf5b646ab9a919108bc0684079ff19e2300d03e81bd5ecaae800cf3f4";
    const int visits=argc>3?std::stoi(argv[3]):100000;
    const bool probe=argc>5&&std::string(argv[5])=="probe";
    const bool fixed=probe||(argc>5&&std::string(argv[5])=="fixed");
    nlohmann::json debug={{"model","Gen30-native"},{"model_sha256",hash},{"input_vcf",true},{"mode",fixed?"fixed_visits":"timed"}};
    Loc selected=Location::getLoc(7,7,15);
    if(applied==0&&!probe) {debug["visits"]=0;debug["nnEvals"]=0;debug["reason"]="empty_board_center";}
    else {
      Logger logger(nullptr,false,false,false,false);
      NNEvaluator evaluator("BZ-R1",path,hash,&logger,1,1,15,15,true,true,14,10,false,"","",false,
        enabled_t::False,enabled_t::True,false,1,std::vector<int>{-1},"bz-r1-20261004",false,0,1);
      evaluator.spawnServerThreads();
      if(probe) {
        NNResultBuf buf;MiscNNInputParams np;np.symmetry=0;
        evaluator.evaluate(board,history,player,np,buf,true);
        nlohmann::json policy=nlohmann::json::array();
        for(int i=0;i<225;i++)policy.push_back(buf.policyResult[i]);
        debug["probe"]={{"policy",policy},{"whiteWinProb",buf.result->whiteWinProb},{"whiteLossProb",buf.result->whiteLossProb},{"noResultProb",buf.result->whiteNoResultProb}};
      }
      SearchParams params;params.numThreads=1;params.nodeTableShardsPowerOfTwo=8;
      params.subtreeValueBiasTableNumShards=256;params.maxVisits=visits;
      params.rootNoiseEnabled=false;params.rootNumSymmetriesToSample=1;params.useVCFInput=true;
      params.rootSymmetryPruning=true;
      // Match Setup::loadParams(SETUP_FOR_ANALYSIS), explicitly disabling all root noise.
      params.cpuctExplorationLog=0.45;params.cpuctUtilityStdevPrior=0.40;
      params.cpuctUtilityStdevPriorWeight=2.0;params.cpuctUtilityStdevScale=0.85;
      params.fpuParentWeightByVisitedPolicy=true;params.fpuParentWeightByVisitedPolicyPow=2.0;
      params.valueWeightExponent=0.25;params.useNoisePruning=true;
      params.useUncertainty=true;params.uncertaintyCoeff=0.25;params.useGraphSearch=true;
      params.rootFpuReductionMax=0.1;params.useLcbForSelection=true;params.lcbStdevs=5.0;
      params.minVisitPropForLCB=0.15;params.useNonBuggyLcb=true;params.rootPruneUselessMoves=true;
      params.subtreeValueBiasWeightExponent=0.85;params.numVirtualLossesPerThread=1.0;
      params.wideRootNoise=0.0;params.chosenMoveTemperature=0;params.chosenMoveTemperatureEarly=0;
      GameLogic::ResultsBeforeNN tactical;tactical.init(board,history,player,true);
      const double timeScale=std::getenv("BZ_TIME_SCALE")?std::stod(std::getenv("BZ_TIME_SCALE")):1.0;
      if(timeScale<=0||timeScale>1)throw StringError("Invalid offline time scale");
      const double target=(requests.size()==1?10.5:5.3)*timeScale;
      params.maxTime=fixed?1e20:std::max(0.001,target-elapsed()-0.35*timeScale);
      debug["time_scale"]=timeScale;
      Search search(params,&evaluator,&logger,"bz-r1-20261004");search.setPosition(player,board,history);
      selected=search.runWholeSearchAndGetMove(player);
      if(selected==Board::PASS_LOC||selected==Board::NULL_LOC||!history.isLegal(board,selected,player))throw StringError("Search returned illegal move");
      ReportedSearchValues values;
      if(search.getRootValues(values))debug["root_winloss_white"]=values.winLossValue;
      debug["visits"]=search.getRootVisits();debug["nnEvals"]=evaluator.numRowsProcessed();debug["reason"]="native_search";
      if(probe) {nlohmann::json analysis;search.getAnalysisJson(P_WHITE,1,false,false,analysis);debug["analysis"]=analysis;}
      // Expose only an actually evaluated tactical result, not a guessed VCF flag.
      debug["vcf_calculated"]=tactical.calculatedVCF;debug["tactical_winner"]=int(tactical.winner);
    }
    struct rusage usage;getrusage(RUSAGE_SELF,&usage);debug["peak_rss_kib"]=usage.ru_maxrss;debug["total_seconds"]=elapsed();
    nlohmann::json output={{"response",{{"x",Location::getX(selected,15)},{"y",Location::getY(selected,15)}}},{"debug",debug}};
    std::cout<<output.dump()<<std::endl;return 0;
  } catch(const std::exception& e) {std::cerr<<"BZ-R1 error: "<<e.what()<<std::endl;return 1;}
}
