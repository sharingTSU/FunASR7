#include "bias-lm.h"
#ifdef _WIN32
#include "fst-types.cc"
#endif
namespace funasr {
void print(std::queue<StateId> &q) {
  std::queue<StateId> data = q;
  while (!data.empty())
  {
    cout << data.front() << " ";
    data.pop();
  }
  cout << endl;
}

void BiasLm::LoadCfgFromYaml(const char* filename, BiasLmOption &opt) {
  YAML::Node config;
  try {
    config = YAML::LoadFile(filename);
  } catch(exception const &e) {
    LOG(INFO) << "Error loading file, yaml file error or not exist.";
    exit(-1);
  }
  try {
    YAML::Node bias_lm_conf = config["bias_lm_conf"];
    opt_.incre_bias_ = bias_lm_conf["increment_weight"].as<float>();
  } catch(exception const &e) {
  }
}

void BiasLm::BuildGraph(std::vector<std::vector<int>> &split_id_vec,
  std::vector<float> &custom_weight) {
  if (split_id_vec.empty()) {
    LOG(INFO) << "Skip building biaslm graph, hotword not exits.";
    return ; 
  }
  assert(split_id_vec.size() == custom_weight.size());
  // Build prefix tree
  std::unique_ptr<fst::StdVectorFst> prefix_tree(new fst::StdVectorFst());
  StateId start_state = prefix_tree->AddState();
  prefix_tree->SetStart(start_state);
  int id = 0;
  for (auto& x : split_id_vec) {
    StateId state = start_state;
    StateId next_state = state;
    float w = custom_weight[id++];
    std::vector<int> split_id = x;
    for (int j = 0; j < split_id.size(); j++) {
      next_state = prefix_tree->AddState();
      if (j == split_id.size() - 1) {
        prefix_tree->SetFinal(next_state, w);
      }
      prefix_tree->AddArc(state, Arc(split_id[j], split_id[j], opt_.incre_bias_, next_state));
      state = next_state;
    }
  }
  graph_ = std::unique_ptr<fst::StdVectorFst>(new fst::StdVectorFst());
  fst::Determinize(*prefix_tree, graph_.get());

  int num_node = graph_->NumStates();
  node_list_.resize(num_node);
  for (auto& x : split_id_vec) {
    StateId cur_state = 0;
    StateId next_state = 0;
    std::vector<int> split_id = x;
    for (int j = 0; j < split_id.size(); j++) {
      Matcher matcher(*graph_, fst::MATCH_INPUT);
      matcher.SetState(cur_state);
      if (matcher.Find(split_id[j])) {
        next_state = matcher.Value().nextstate;
        if (graph_->Final(next_state) != Weight::Zero()) {
          node_list_[next_state].is_final_ = true;
        }
        node_list_[next_state].score_ = opt_.incre_bias_ * (j + 1);
        cur_state = next_state;
      }
    }
  }
  
  // Build Aho-Corasick Automata
  std::queue<StateId> q;
  Matcher matcher(*graph_, fst::MATCH_INPUT);
  // Back off state of all child nodes of the root node points to the root node
  for (ArcIterator aiter(*graph_, start_state); !aiter.Done(); aiter.Next()) {
    const Arc& arc = aiter.Value();
    node_list_[arc.nextstate].back_off_ = start_state;
    float back_off_score = (node_list_[arc.nextstate].is_final_ ? 0 :
      node_list_[start_state].score_ - node_list_[arc.nextstate].score_);
    graph_->AddArc(arc.nextstate, Arc(0, 0, back_off_score, start_state));
    q.push(arc.nextstate);
  }
  while (!q.empty()) {
    StateId state_id = q.front();
    q.pop();
    for (ArcIterator aiter(*graph_, state_id); !aiter.Done(); aiter.Next()) {
      const Arc& arc = aiter.Value();
      StateId next_state = arc.nextstate;
      StateId temp_state = node_list_[state_id].back_off_;
      if (next_state == start_state || next_state == temp_state) { 
        continue; 
      }
      while (true) {
        matcher.SetState(temp_state);
        if (matcher.Find(arc.ilabel)) {
          node_list_[next_state].back_off_ = matcher.Value().nextstate;
          break;
        } else if (temp_state == start_state) {
          node_list_[next_state].back_off_ = start_state;
          break;
        }
        temp_state = node_list_[temp_state].back_off_;
      }
      float back_off_score = (node_list_[next_state].is_final_ ? 0 :
        node_list_[node_list_[next_state].back_off_].score_ -
        node_list_[next_state].score_);
      graph_->AddArc(next_state, Arc(0, 0, back_off_score, 
        node_list_[next_state].back_off_));
      q.push(next_state);
    }
  }
  fst::ArcSort(graph_.get(), fst::StdILabelCompare());
  //graph_->Write("graph.final.fst");
}

float BiasLm::BiasLmScore(const StateId &his_state, const Label &lab, Label &new_state) {
  if (lab < 1 || lab > phn_set_.Size() || !graph_) { return VALUE_ZERO; }
  StateId cur_state = his_state;
  StateId next_state;
  float score = VALUE_ZERO;
  Matcher matcher(*graph_, fst::MATCH_INPUT);
  
  std::vector<ArcActivationLog> temp_logs;
  
  while (true) {
    StateId prev_state = cur_state;
    matcher.SetState(cur_state);
    if (matcher.Find(lab)) {
      next_state = matcher.Value().nextstate;
      float arc_weight = matcher.Value().weight.Value();
      score += arc_weight;
      
      if (debug_mode_) {
        ArcActivationLog log;
        log.timestamp = GetCurrentTimestamp();
        log.from_state = cur_state;
        log.to_state = next_state;
        log.label = lab;
        log.phone_label = GetPhoneLabel(lab);
        log.weight_gain = arc_weight;
        log.is_backoff = false;
        log.frame_idx = current_frame_;
        temp_logs.push_back(log);
      }
      
      if (node_list_[next_state].is_final_) {
        float final_weight = graph_->Final(next_state).Value();
        score = score + final_weight;
        
        if (debug_mode_) {
          ArcActivationLog log;
          log.timestamp = GetCurrentTimestamp();
          log.from_state = next_state;
          log.to_state = next_state;
          log.label = 0;
          log.phone_label = "FINAL_WEIGHT";
          log.weight_gain = final_weight;
          log.is_backoff = false;
          log.frame_idx = current_frame_;
          temp_logs.push_back(log);
        }
      }
      cur_state = next_state;
      break;
    } else {
      ArcIterator aiter(*graph_, cur_state);
      const Arc& arc = aiter.Value();
      if (arc.ilabel == 0) {
        float backoff_weight = arc.weight.Value();
        score += backoff_weight;
        next_state = arc.nextstate;
        
        if (debug_mode_) {
          ArcActivationLog log;
          log.timestamp = GetCurrentTimestamp();
          log.from_state = cur_state;
          log.to_state = next_state;
          log.label = 0;
          log.phone_label = "ε (backoff)";
          log.weight_gain = backoff_weight;
          log.is_backoff = true;
          log.frame_idx = current_frame_;
          temp_logs.push_back(log);
        }
        
        cur_state = next_state;
      }
      if (prev_state == ROOT_NODE && cur_state == ROOT_NODE) {
        break;
      }
    }
  }
  
  if (debug_mode_ && !temp_logs.empty()) {
    for (const auto& log : temp_logs) {
      arc_activation_logs_.push_back(log);
    }
  }
  
  new_state = cur_state;
  return score;
}

void BiasLm::VocabIdToPhnIdVector(int vocab_id, std::vector<int> &phn_ids) {
  bool is_oov = false;
  phn_ids.clear();
  std::string word = vocab_.Id2String(vocab_id);
  std::vector<std::string> phn_vec;
  Utf8ToCharset(word, phn_vec);
  for (auto& phn : phn_vec) {
    if (!phn_set_.Find(phn)) {
      is_oov = true;
      break;
    } else {
      phn_ids.push_back(phn_set_.String2Id(phn));
    }
  }
  if (is_oov) { phn_ids.clear(); }
}

std::string BiasLm::GetPhoneLabel(int phone_id) {
  if (phone_id < 0 || phone_id >= phn_set_.Size()) { return ""; }
  return phn_set_.Id2String(phone_id);
}

void BiasLm::StoreHotwordInfo(const std::vector<std::vector<int>> &split_id_vec,
                               const std::vector<float> &custom_weight,
                               const std::vector<std::string> &hotword_texts) {
  hotword_phone_ids_ = split_id_vec;
  hotword_weights_ = custom_weight;
  hotword_texts_ = hotword_texts;
}

std::string BiasLm::GetStateLabel(StateId state_id) {
  std::stringstream ss;
  ss << "S" << state_id;
  
  if (state_id == 0) {
    ss << " (ROOT)";
  }
  
  if (state_id < node_list_.size()) {
    const Node &node = node_list_[state_id];
    if (node.is_final_) {
      ss << " [FINAL]";
    }
    if (node.back_off_ != -1 && node.back_off_ != state_id) {
      ss << " backoff=" << node.back_off_;
    }
    ss << " score=" << node.score_;
  }
  
  return ss.str();
}

std::string BiasLm::GetArcLabel(const Arc &arc) {
  std::stringstream ss;
  
  if (arc.ilabel == 0) {
    ss << "ε (backoff)";
  } else {
    std::string phone_label = GetPhoneLabel(arc.ilabel);
    if (!phone_label.empty()) {
      ss << phone_label;
    } else {
      ss << "id:" << arc.ilabel;
    }
  }
  
  ss << " / " << arc.weight.Value();
  
  return ss.str();
}

std::string BiasLm::ExportToDotString() {
  if (!graph_) {
    return "digraph G {}";
  }
  
  std::stringstream dot;
  dot << "digraph WFST_HotwordNetwork {" << std::endl;
  dot << "  rankdir=LR;" << std::endl;
  dot << "  node [shape=circle, style=filled, fillcolor=white];" << std::endl;
  dot << "  edge [fontsize=10];" << std::endl;
  dot << std::endl;
  
  dot << "  // Start state" << std::endl;
  dot << "  0 [shape=doublecircle, fillcolor=lightgreen, label=\"" << GetStateLabel(0) << "\"];" << std::endl;
  dot << std::endl;
  
  int num_states = graph_->NumStates();
  for (StateId s = 1; s < num_states; ++s) {
    bool is_final = (s < node_list_.size() && node_list_[s].is_final_);
    bool has_backoff = (s < node_list_.size() && node_list_[s].back_off_ != -1 && node_list_[s].back_off_ != s);
    
    dot << "  " << s << " [";
    if (is_final) {
      dot << "shape=doublecircle, fillcolor=lightblue, ";
    } else if (has_backoff) {
      dot << "fillcolor=lightyellow, ";
    }
    dot << "label=\"" << GetStateLabel(s) << "\"];" << std::endl;
  }
  dot << std::endl;
  
  dot << "  // Normal arcs (non-backoff)" << std::endl;
  for (StateId s = 0; s < num_states; ++s) {
    for (ArcIterator aiter(*graph_, s); !aiter.Done(); aiter.Next()) {
      const Arc &arc = aiter.Value();
      
      std::string color = "black";
      std::string style = "solid";
      
      if (arc.ilabel == 0) {
        color = "red";
        style = "dashed";
        dot << "  // Backoff arc" << std::endl;
      }
      
      dot << "  " << s << " -> " << arc.nextstate 
          << " [label=\"" << GetArcLabel(arc) << "\"";
      if (color != "black") {
        dot << ", color=" << color;
      }
      if (style != "solid") {
        dot << ", style=" << style;
      }
      dot << "];" << std::endl;
    }
  }
  dot << std::endl;
  
  if (!hotword_texts_.empty()) {
    dot << "  // Hotword legend" << std::endl;
    dot << "  subgraph cluster_legend {" << std::endl;
    dot << "    style=filled;" << std::endl;
    dot << "    color=lightgray;" << std::endl;
    dot << "    label=\"Hotwords\";" << std::endl;
    dot << "    node [shape=plaintext];" << std::endl;
    
    for (size_t i = 0; i < hotword_texts_.size(); ++i) {
      dot << "    hw" << i << " [label=\"" << hotword_texts_[i] 
          << " (weight=" << hotword_weights_[i] << ")\"];" << std::endl;
    }
    dot << "  }" << std::endl;
  }
  
  dot << "}" << std::endl;
  
  return dot.str();
}

bool BiasLm::ExportToDot(const std::string &filepath) {
  std::string dot_content = ExportToDotString();
  
  std::ofstream outfile(filepath);
  if (!outfile.is_open()) {
    LOG(ERROR) << "Failed to open file for writing: " << filepath;
    return false;
  }
  
  outfile << dot_content;
  outfile.close();
  
  LOG(INFO) << "Successfully exported WFST graph to: " << filepath;
  return true;
}
}
