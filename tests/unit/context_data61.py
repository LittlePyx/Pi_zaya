from __future__ import annotations

ROWS = [{'dataset': 'new14',
  'mode': 'hybrid_local',
  'id': 'noisier-output-correction',
  'body': 'In standard Noisier2Noise with identically distributed additive noise, the clean estimate is recovered by '
          'doubling the network\'s output and subtracting its input [1](#kb-cite-cb2c8a62f1-1 "source: '
          'noisier2noise.pdf | ref 1 | Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
          'Noisier2Noise").\n'
          '\n'
          'The correction step doubles that output and subtracts the input $Z$: [1](#kb-cite-cb2c8a62f1-1 "source: '
          'noisier2noise.pdf | ref 1 | Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
          'Noisier2Noise")\n'
          '\n'
          '$$E[X|Z] = 2E[Y|Z] - Z$$\n'
          '\n'
          'The paper notes that without this correction step, the raw output of the network is still noisy '
          '[1](#kb-cite-2d456846ee-1 "source: noisier2noise.pdf | ref 1 | Noisier2Noise: Learning to Denoise from '
          'Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise").',
  'body_sha256': '277df8459acecfac362ac25dcdc2fb9258e704227a5506389c08f5c27369b748',
  'start': 391,
  'end': 548,
  'card': {'num': 1,
           'anchor': 'kb-cite-cb2c8a62f1-1',
           'source_name': 'noisier2noise.pdf',
           'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\independent-source26\\markdown\\noisier2noise\\noisier2noise.en.md',
           'raw': 'We can therefore recover an estimate of the clean image by doubling our network’s output and '
                  'subtracting its input.',
           'title': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
           'authors': '',
           'venue': '',
           'year': '',
           'volume': '',
           'issue': '',
           'pages': '',
           'doi': '',
           'doi_url': '',
           'cite_fmt': '',
           'is_inpaper': False,
           'linked_nums': [1],
           'evidence_fingerprint': '7cb7d549f94eb8a738e1',
           'citation_route': 'system_a',
           'routing_reason': 'retrieval_hit',
           'routing_confidence': 0.9,
           'summary_line': 'We can therefore recover an estimate of the clean image by doubling our network’s output '
                           'and subtracting its input.',
           'summary_source': 'citation_plan_claim_window',
           'answer_claim': 'In standard Noisier2Noise with identically distributed additive noise, the clean estimate '
                           "is recovered by doubling the network's output and subtracting its input .",
           'heading_path': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                           'Noisier2Noise',
           'evidence_quote': 'We can therefore recover an estimate of the clean image by doubling our network’s output '
                             'and subtracting its input.',
           'evidence_source': 'verified_source_excerpt',
           'location_label': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                             'Noisier2Noise · p. 3 · paragraph',
           'support_relation': 'This citation reuses the source evidence actually supplied during answer generation '
                               'and matches the claim terms clean、doubling、estimate、input.',
           'why_line': '',
           'block_id': 'blk_81086e790000_00044',
           'anchor_id': 'p_00030',
           'anchor_kind': 'paragraph',
           'page_start': 3,
           'page_end': 3,
           'score': 28.038252283165697,
           'binding_status': 'grounded',
           'binding_confidence': 0.9,
           'binding_reason': 'This citation reuses the source evidence actually supplied during answer generation and '
                             'matches the claim terms clean、doubling、estimate、input.',
           'binding_overlap_terms': ['clean',
                                     'doubling',
                                     'estimate',
                                     'input',
                                     'its',
                                     'network',
                                     'noisier2noise',
                                     'output',
                                     'subtracting',
                                     'the'],
           'card_kind': 'answer_evidence',
           'card_title': 'noisier2noise.pdf',
           'card_subtitle': 'Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise · p. 3 · '
                            'paragraph',
           'card_takeaway_label': 'Evidence focus',
           'card_takeaway': '',
           'card_claim_label': 'Answer point',
           'card_claim': 'In standard Noisier2Noise with identically distributed additive noise, the clean estimate is '
                         "recovered by doubling the network's output and subtracting its input .",
           'card_locator_label': 'Source location',
           'card_locator': 'Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise · p. 3 · '
                           'paragraph',
           'card_evidence_label': 'Source evidence',
           'card_evidence': 'We can therefore recover an estimate of the clean image by doubling our network’s output '
                            'and subtracting its input.',
           'card_context_summary': '',
           'card_reference_label': '',
           'card_reference_entry': '',
           'card_support_label': '',
           'card_support_explanation': '',
           'card_quality_label': 'Evidence matched',
           'card_quality_score': 0.9,
           'card_quality_flags': [],
           'card_warning': '',
           'card_flow': [],
           'system_b_trace_complete': False,
           'system_b_trace_score': 0.0,
           'system_b_trace_reason': '',
           'system_b_trace_flags': [],
           'system_b_trace_steps': [],
           'system_b_trace_answer': '',
           'system_b_trace_context': '',
           'system_b_trace_reference': '',
           'system_b_trace_locator': '',
           'system_b_trace_source': '',
           'citation_budget_key': 'plan:16759ec6fc8d7cca19da9894fc31b127e6b9d4d3',
           'occurrence_specific': False,
           'answer_claims': ['In standard Noisier2Noise with identically distributed additive noise, the clean '
                             "estimate is recovered by doubling the network's output and subtracting its input.",
                             'The correction step doubles that output and subtracts the input $Z$:',
                             'The paper notes that without this correction step, the raw output of the network is '
                             'still noisy.',
                             'In standard Noisier2Noise with identically distributed additive noise, the clean '
                             "estimate is recovered by doubling the network's output and subtracting its input .",
                             'In standard Noisier2Noise with identically distributed additive noise, the clean '
                             "estimate is recovered by doubling the network's output and subtracting its input [1].",
                             'The correction step doubles that output and subtracts the input $Z$: [1]',
                             'The paper notes that without this correction step, the raw output of the network is '
                             'still noisy .',
                             'The paper notes that without this correction step, the raw output of the network is '
                             'still noisy [1].'],
           'evidence_pick_score': 11.45,
           'citation_plan_slot': True,
           'passage_bound_claims': ['In standard Noisier2Noise with identically distributed additive noise, the clean '
                                    "estimate is recovered by doubling the network's output and subtracting its input "
                                    '[1].',
                                    'The correction step doubles that output and subtracts the input $Z$: [1]'],
           'compound_plan_evidence': False,
           'selection_reason': 'prompt_contract_block',
           'strict_locate': True,
           'render_locale': 'en',
           'card_display_contract_version': 2,
           'card_visible_sections': ['evidence', 'locator'],
           'card_view': {'version': 2,
                         'route': 'system_a',
                         'kind': 'answer_evidence',
                         'header': {'kicker': 'Answer evidence',
                                    'title': 'noisier2noise.pdf',
                                    'subtitle': 'Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                                                'Noisier2Noise · p. 3 · paragraph'},
                         'sections': [{'id': 'evidence',
                                       'label': 'Source evidence',
                                       'text': 'We can therefore recover an estimate of the clean image by doubling '
                                               'our network’s output and subtracting its input.',
                                       'kind': 'quote',
                                       'hint': '',
                                       'tone': ''},
                                      {'id': 'locator',
                                       'label': 'Source location',
                                       'text': 'Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                                               'Noisier2Noise · p. 3 · paragraph',
                                       'kind': 'locator',
                                       'hint': '',
                                       'tone': ''}],
                         'summary': 'We can therefore recover an estimate of the clean image by doubling our network’s '
                                    'output and subtracting its input.',
                         'quality': {'label': 'Evidence matched', 'score': 0.9, 'flags': [], 'warning': ''}},
           'metadata_export_acceptance': {'contract_version': 1,
                                          'quality_ok': False,
                                          'export_ready': False,
                                          'export_mode': '',
                                          'required_fields': ['source', 'title', 'authors', 'venue', 'year', 'doi'],
                                          'field_ready': {'source': True,
                                                          'title': True,
                                                          'authors': False,
                                                          'venue': False,
                                                          'year': False,
                                                          'doi': False},
                                          'missing_fields': ['authors', 'venue', 'year', 'doi'],
                                          'issue_codes': ['missing_authors',
                                                          'missing_venue',
                                                          'missing_year',
                                                          'missing_doi'],
                                          'score': 36,
                                          'doi': '',
                                          'summary': {'present': True,
                                                      'export_ready': True,
                                                      'status': 'grounded',
                                                      'score': 0,
                                                      'source': 'citation_plan_claim_window',
                                                      'provider': '',
                                                      'issues': []},
                                          'summary_export_ready': True,
                                          'summary_status': 'grounded'},
           'reader_evidence_quote': 'We can therefore recover an estimate of the clean image by doubling our network’s '
                                    'output and subtracting its input. Intuitively, our network learns to output an '
                                    'image halfway between its doubly-noisy input and its best estimate of the clean '
                                    'image. By taking a second step in the direction from its input to this output, we '
                                    'can generate an estimate of the clean image. We note that, in practice, there are '
                                    'many plausible clean images which could generate a particular noisy realization. '
                                    'Thus, E [ X | Z ] will not be an exact reconstruction of the true clean image, '
                                    'but will instead be the mean of this set of plausible clean images. This is the '
                                    'same uncertainty faced in a setting with clean training targets.',
           'reader_evidence_source': 'verified_source_block',
           'citation_plan_evidence_selection_reason': 'prompt_contract_block',
           'source_excerpt_previous_source': 'citation_plan_claim_window',
           'answer_hit_num': 1,
           'original_num': 1,
           'answer_hit_linked_nums': [1],
           'display_num': 1},
  'cards': [{'num': 1,
             'anchor': 'kb-cite-cb2c8a62f1-1',
             'source_name': 'noisier2noise.pdf',
             'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\independent-source26\\markdown\\noisier2noise\\noisier2noise.en.md',
             'raw': 'We can therefore recover an estimate of the clean image by doubling our network’s output and '
                    'subtracting its input.',
             'title': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
             'authors': '',
             'venue': '',
             'year': '',
             'volume': '',
             'issue': '',
             'pages': '',
             'doi': '',
             'doi_url': '',
             'cite_fmt': '',
             'is_inpaper': False,
             'linked_nums': [1],
             'evidence_fingerprint': '7cb7d549f94eb8a738e1',
             'citation_route': 'system_a',
             'routing_reason': 'retrieval_hit',
             'routing_confidence': 0.9,
             'summary_line': 'We can therefore recover an estimate of the clean image by doubling our network’s output '
                             'and subtracting its input.',
             'summary_source': 'citation_plan_claim_window',
             'answer_claim': 'In standard Noisier2Noise with identically distributed additive noise, the clean '
                             "estimate is recovered by doubling the network's output and subtracting its input .",
             'heading_path': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                             'Noisier2Noise',
             'evidence_quote': 'We can therefore recover an estimate of the clean image by doubling our network’s '
                               'output and subtracting its input.',
             'evidence_source': 'verified_source_excerpt',
             'location_label': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                               'Noisier2Noise · p. 3 · paragraph',
             'support_relation': 'This citation reuses the source evidence actually supplied during answer generation '
                                 'and matches the claim terms clean、doubling、estimate、input.',
             'why_line': '',
             'block_id': 'blk_81086e790000_00044',
             'anchor_id': 'p_00030',
             'anchor_kind': 'paragraph',
             'page_start': 3,
             'page_end': 3,
             'score': 28.038252283165697,
             'binding_status': 'grounded',
             'binding_confidence': 0.9,
             'binding_reason': 'This citation reuses the source evidence actually supplied during answer generation '
                               'and matches the claim terms clean、doubling、estimate、input.',
             'binding_overlap_terms': ['clean',
                                       'doubling',
                                       'estimate',
                                       'input',
                                       'its',
                                       'network',
                                       'noisier2noise',
                                       'output',
                                       'subtracting',
                                       'the'],
             'card_kind': 'answer_evidence',
             'card_title': 'noisier2noise.pdf',
             'card_subtitle': 'Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise · p. 3 · '
                              'paragraph',
             'card_takeaway_label': 'Evidence focus',
             'card_takeaway': '',
             'card_claim_label': 'Answer point',
             'card_claim': 'In standard Noisier2Noise with identically distributed additive noise, the clean estimate '
                           "is recovered by doubling the network's output and subtracting its input .",
             'card_locator_label': 'Source location',
             'card_locator': 'Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise · p. 3 · '
                             'paragraph',
             'card_evidence_label': 'Source evidence',
             'card_evidence': 'We can therefore recover an estimate of the clean image by doubling our network’s '
                              'output and subtracting its input.',
             'card_context_summary': '',
             'card_reference_label': '',
             'card_reference_entry': '',
             'card_support_label': '',
             'card_support_explanation': '',
             'card_quality_label': 'Evidence matched',
             'card_quality_score': 0.9,
             'card_quality_flags': [],
             'card_warning': '',
             'card_flow': [],
             'system_b_trace_complete': False,
             'system_b_trace_score': 0.0,
             'system_b_trace_reason': '',
             'system_b_trace_flags': [],
             'system_b_trace_steps': [],
             'system_b_trace_answer': '',
             'system_b_trace_context': '',
             'system_b_trace_reference': '',
             'system_b_trace_locator': '',
             'system_b_trace_source': '',
             'citation_budget_key': 'plan:16759ec6fc8d7cca19da9894fc31b127e6b9d4d3',
             'occurrence_specific': False,
             'answer_claims': ['In standard Noisier2Noise with identically distributed additive noise, the clean '
                               "estimate is recovered by doubling the network's output and subtracting its input.",
                               'The correction step doubles that output and subtracts the input $Z$:',
                               'The paper notes that without this correction step, the raw output of the network is '
                               'still noisy.',
                               'In standard Noisier2Noise with identically distributed additive noise, the clean '
                               "estimate is recovered by doubling the network's output and subtracting its input .",
                               'In standard Noisier2Noise with identically distributed additive noise, the clean '
                               "estimate is recovered by doubling the network's output and subtracting its input [1].",
                               'The correction step doubles that output and subtracts the input $Z$: [1]',
                               'The paper notes that without this correction step, the raw output of the network is '
                               'still noisy .',
                               'The paper notes that without this correction step, the raw output of the network is '
                               'still noisy [1].'],
             'evidence_pick_score': 11.45,
             'citation_plan_slot': True,
             'passage_bound_claims': ['In standard Noisier2Noise with identically distributed additive noise, the '
                                      "clean estimate is recovered by doubling the network's output and subtracting "
                                      'its input [1].',
                                      'The correction step doubles that output and subtracts the input $Z$: [1]'],
             'compound_plan_evidence': False,
             'selection_reason': 'prompt_contract_block',
             'strict_locate': True,
             'render_locale': 'en',
             'card_display_contract_version': 2,
             'card_visible_sections': ['evidence', 'locator'],
             'card_view': {'version': 2,
                           'route': 'system_a',
                           'kind': 'answer_evidence',
                           'header': {'kicker': 'Answer evidence',
                                      'title': 'noisier2noise.pdf',
                                      'subtitle': 'Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                                                  'Noisier2Noise · p. 3 · paragraph'},
                           'sections': [{'id': 'evidence',
                                         'label': 'Source evidence',
                                         'text': 'We can therefore recover an estimate of the clean image by doubling '
                                                 'our network’s output and subtracting its input.',
                                         'kind': 'quote',
                                         'hint': '',
                                         'tone': ''},
                                        {'id': 'locator',
                                         'label': 'Source location',
                                         'text': 'Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                                                 'Noisier2Noise · p. 3 · paragraph',
                                         'kind': 'locator',
                                         'hint': '',
                                         'tone': ''}],
                           'summary': 'We can therefore recover an estimate of the clean image by doubling our '
                                      'network’s output and subtracting its input.',
                           'quality': {'label': 'Evidence matched', 'score': 0.9, 'flags': [], 'warning': ''}},
             'metadata_export_acceptance': {'contract_version': 1,
                                            'quality_ok': False,
                                            'export_ready': False,
                                            'export_mode': '',
                                            'required_fields': ['source', 'title', 'authors', 'venue', 'year', 'doi'],
                                            'field_ready': {'source': True,
                                                            'title': True,
                                                            'authors': False,
                                                            'venue': False,
                                                            'year': False,
                                                            'doi': False},
                                            'missing_fields': ['authors', 'venue', 'year', 'doi'],
                                            'issue_codes': ['missing_authors',
                                                            'missing_venue',
                                                            'missing_year',
                                                            'missing_doi'],
                                            'score': 36,
                                            'doi': '',
                                            'summary': {'present': True,
                                                        'export_ready': True,
                                                        'status': 'grounded',
                                                        'score': 0,
                                                        'source': 'citation_plan_claim_window',
                                                        'provider': '',
                                                        'issues': []},
                                            'summary_export_ready': True,
                                            'summary_status': 'grounded'},
             'reader_evidence_quote': 'We can therefore recover an estimate of the clean image by doubling our '
                                      'network’s output and subtracting its input. Intuitively, our network learns to '
                                      'output an image halfway between its doubly-noisy input and its best estimate of '
                                      'the clean image. By taking a second step in the direction from its input to '
                                      'this output, we can generate an estimate of the clean image. We note that, in '
                                      'practice, there are many plausible clean images which could generate a '
                                      'particular noisy realization. Thus, E [ X | Z ] will not be an exact '
                                      'reconstruction of the true clean image, but will instead be the mean of this '
                                      'set of plausible clean images. This is the same uncertainty faced in a setting '
                                      'with clean training targets.',
             'reader_evidence_source': 'verified_source_block',
             'citation_plan_evidence_selection_reason': 'prompt_contract_block',
             'source_excerpt_previous_source': 'citation_plan_claim_window',
             'answer_hit_num': 1,
             'original_num': 1,
             'answer_hit_linked_nums': [1],
             'display_num': 1},
            {'num': 1,
             'anchor': 'kb-cite-2d456846ee-1',
             'source_name': 'noisier2noise.pdf',
             'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\independent-source26\\markdown\\noisier2noise\\noisier2noise.en.md',
             'raw': 'Note that without our correction step, the raw output of the network is still noisy.',
             'title': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise',
             'authors': '',
             'venue': '',
             'year': '',
             'volume': '',
             'issue': '',
             'pages': '',
             'doi': '',
             'doi_url': '',
             'cite_fmt': '',
             'is_inpaper': False,
             'linked_nums': [1],
             'evidence_fingerprint': 'd35007946d5f916d9c2f',
             'citation_route': 'system_a',
             'routing_reason': 'retrieval_hit',
             'routing_confidence': 0.9,
             'summary_line': 'Note that without our correction step, the raw output of the network is still noisy.',
             'summary_source': 'citation_plan_claim_window',
             'answer_claim': 'The paper notes that without this correction step, the raw output of the network is '
                             'still noisy .',
             'heading_path': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                             'Noisier2Noise',
             'evidence_quote': 'Note that without our correction step, the raw output of the network is still noisy.',
             'evidence_source': 'verified_source_excerpt',
             'location_label': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                               'Noisier2Noise · p. 4 · paragraph',
             'support_relation': 'This citation reuses the source evidence actually supplied during answer generation '
                                 'and matches the claim terms correction、network、noisy、output.',
             'why_line': '',
             'block_id': 'blk_81086e790000_00053',
             'anchor_id': 'p_00036',
             'anchor_kind': 'paragraph',
             'page_start': 4,
             'page_end': 4,
             'score': 28.038252283165697,
             'binding_status': 'grounded',
             'binding_confidence': 0.9,
             'binding_reason': 'This citation reuses the source evidence actually supplied during answer generation '
                               'and matches the claim terms correction、network、noisy、output.',
             'binding_overlap_terms': ['correction',
                                       'network',
                                       'noisy',
                                       'output',
                                       'raw',
                                       'step',
                                       'still',
                                       'the',
                                       'without'],
             'card_kind': 'answer_evidence',
             'card_title': 'noisier2noise.pdf',
             'card_subtitle': 'Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise · p. 4 · '
                              'paragraph',
             'card_takeaway_label': 'Evidence focus',
             'card_takeaway': '',
             'card_claim_label': 'Answer point',
             'card_claim': 'The paper notes that without this correction step, the raw output of the network is still '
                           'noisy .',
             'card_locator_label': 'Source location',
             'card_locator': 'Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. Noisier2Noise · p. 4 · '
                             'paragraph',
             'card_evidence_label': 'Source evidence',
             'card_evidence': 'Note that without our correction step, the raw output of the network is still noisy.',
             'card_context_summary': '',
             'card_reference_label': '',
             'card_reference_entry': '',
             'card_support_label': '',
             'card_support_explanation': '',
             'card_quality_label': 'Evidence matched',
             'card_quality_score': 0.9,
             'card_quality_flags': ['claim_duplicates_evidence', 'occurrence_specific_claim'],
             'card_warning': '',
             'card_flow': [],
             'system_b_trace_complete': False,
             'system_b_trace_score': 0.0,
             'system_b_trace_reason': '',
             'system_b_trace_flags': [],
             'system_b_trace_steps': [],
             'system_b_trace_answer': '',
             'system_b_trace_context': '',
             'system_b_trace_reference': '',
             'system_b_trace_locator': '',
             'system_b_trace_source': '',
             'citation_budget_key': 'plan:3d15699c14f9adfac2205fd80bb994760ebfc8b9',
             'occurrence_specific': True,
             'answer_claims': ['In standard Noisier2Noise with identically distributed additive noise, the clean '
                               "estimate is recovered by doubling the network's output and subtracting its input.",
                               'The correction step doubles that output and subtracts the input $Z$:',
                               'The paper notes that without this correction step, the raw output of the network is '
                               'still noisy.',
                               'In standard Noisier2Noise with identically distributed additive noise, the clean '
                               "estimate is recovered by doubling the network's output and subtracting its input .",
                               'In standard Noisier2Noise with identically distributed additive noise, the clean '
                               "estimate is recovered by doubling the network's output and subtracting its input [1].",
                               'The correction step doubles that output and subtracts the input $Z$: [1]',
                               'The paper notes that without this correction step, the raw output of the network is '
                               'still noisy .',
                               'The paper notes that without this correction step, the raw output of the network is '
                               'still noisy [1].'],
             'evidence_pick_score': 11.45,
             'citation_plan_slot': True,
             'passage_bound_claims': ['The paper notes that without this correction step, the raw output of the '
                                      'network is still noisy [1].'],
             'compound_plan_evidence': False,
             'selection_reason': 'claim_source_passage',
             'strict_locate': True,
             'render_locale': 'en',
             'card_display_contract_version': 2,
             'card_visible_sections': ['evidence', 'locator'],
             'card_view': {'version': 2,
                           'route': 'system_a',
                           'kind': 'answer_evidence',
                           'header': {'kicker': 'Answer evidence',
                                      'title': 'noisier2noise.pdf',
                                      'subtitle': 'Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                                                  'Noisier2Noise · p. 4 · paragraph'},
                           'sections': [{'id': 'evidence',
                                         'label': 'Source evidence',
                                         'text': 'Note that without our correction step, the raw output of the network '
                                                 'is still noisy.',
                                         'kind': 'quote',
                                         'hint': '',
                                         'tone': ''},
                                        {'id': 'locator',
                                         'label': 'Source location',
                                         'text': 'Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                                                 'Noisier2Noise · p. 4 · paragraph',
                                         'kind': 'locator',
                                         'hint': '',
                                         'tone': ''}],
                           'summary': 'Note that without our correction step, the raw output of the network is still '
                                      'noisy.',
                           'quality': {'label': 'Evidence matched',
                                       'score': 0.9,
                                       'flags': ['claim_duplicates_evidence', 'occurrence_specific_claim'],
                                       'warning': ''}},
             'metadata_export_acceptance': {'contract_version': 1,
                                            'quality_ok': False,
                                            'export_ready': False,
                                            'export_mode': '',
                                            'required_fields': ['source', 'title', 'authors', 'venue', 'year', 'doi'],
                                            'field_ready': {'source': True,
                                                            'title': True,
                                                            'authors': False,
                                                            'venue': False,
                                                            'year': False,
                                                            'doi': False},
                                            'missing_fields': ['authors', 'venue', 'year', 'doi'],
                                            'issue_codes': ['missing_authors',
                                                            'missing_venue',
                                                            'missing_year',
                                                            'missing_doi'],
                                            'score': 36,
                                            'doi': '',
                                            'summary': {'present': True,
                                                        'export_ready': True,
                                                        'status': 'grounded',
                                                        'score': 0,
                                                        'source': 'citation_plan_claim_window',
                                                        'provider': '',
                                                        'issues': []},
                                            'summary_export_ready': True,
                                            'summary_status': 'grounded'},
             'reader_evidence_quote': '(bottom right). Note that without our correction step, the raw output of the '
                                      'network is still noisy. Indeed, we should expect it to have noise with a '
                                      'standard deviation of',
             'reader_evidence_source': 'verified_source_block',
             'source_excerpt_previous_source': 'citation_plan_claim_window',
             'answer_hit_num': 1,
             'original_num': 1,
             'answer_hit_linked_nums': [1],
             'display_num': 1}]},
 {'dataset': 'original24',
  'mode': 'hybrid_local',
  'id': 'n2s-assumptions',
  'body': 'Unbiasedness. Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the measurement '
          'x is required to be an unbiased estimator of the true signal y [1](#kb-cite-569e8ef9ac-1 "source: '
          'noise2self.pdf | ref 1 | 1. Introduction / J minimizing (1) satisfies"). The retrieved passage cuts off '
          'right after "i.e.", so the explicit equation for this condition is not available in the retrieved '
          'evidence.\n'
          '\n'
          'Conditional independence. The paper frames its method around "groups of features whose noise is independent '
          'conditional on the true signal to predict one another" [1](#kb-cite-246f01cdd9-1 "source: noise2self.pdf | '
          'ref 1 | 1. Introduction").\n'
          '\n'
          'Given a J-invariant function f (whose values on dimensions J do not depend on x restricted to J), the '
          'proposition yields [1](#kb-cite-464953aa76-1 "source: noise2self.pdf | ref 1 | 1. Introduction / Figure '
          '1")\n'
          '\n'
          '$$\n'
          'E \\| f(x) - x \\|^2 = E \\| f(x) - y \\|^2 + E \\| x - y \\|^2.\n'
          '$$\n'
          '\n'
          '原文等式 / Source equation.\n'
          '\n'
          'This identity is what lets minimizing the self-supervised loss on the left also minimize the supervised '
          'loss to y.\n'
          '\n'
          'Reading suggestion: the exact "i.e." clause defining unbiasedness, and the precise statement of the '
          'conditional-independence assumption, are cut off in the retrieved snippet — check the full Proposition 1 '
          'statement on p. 2 of the paper for the formal wording.\n'
          '\n'
          'Source-grounded detail: Unbiasedness means that for a fixed true signal, the noisy measurement averages to '
          'that signal (no systematic offset), rather than every individual measurement being noise-free. "Suppose x '
          'is an unbiased estimator of y" [1](#kb-cite-569e8ef9ac-1 "source: noise2self.pdf | ref 1 | 1. Introduction '
          '/ J minimizing (1) satisfies").',
  'body_sha256': 'ba8f4da50d73459a9bf839615324091b37a58b3077c3aa5df2b75ef5eb26fbc6',
  'start': 783,
  'end': 871,
  'card': {'num': 1,
           'anchor': 'kb-cite-464953aa76-1',
           'source_name': 'noise2self.pdf',
           'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\r48\\markdown\\noise2self\\noise2self.en.md',
           'raw': '(a) The box represents the dimensions of the measurement x. J is a subset of the dimensions, and f '
                  'is a J-invariant function: it has the property that the value of f(x) restricted to dimensions in '
                  'J, f(x)J, does not depend on the value of x restricted to J, xJ. This enables self-supervision when '
                  'the noise in the data is conditionally independent between sets of dimensions.',
           'title': '1. Introduction / Figure 1',
           'authors': '',
           'venue': '',
           'year': '',
           'volume': '',
           'issue': '',
           'pages': '',
           'doi': '',
           'doi_url': '',
           'cite_fmt': '',
           'is_inpaper': False,
           'linked_nums': [1],
           'evidence_fingerprint': 'c662c6847cde0070d0c1',
           'citation_route': 'system_a',
           'routing_reason': 'retrieval_hit',
           'routing_confidence': 0.9,
           'summary_line': '(a) The box represents the dimensions of the measurement x. J is a subset of the '
                           'dimensions, and f is a J-invariant function: it has the property that the value of f(x) '
                           'restricted to dimensions in J, f(x)J, does not depend on the value of x restricted to J, '
                           'xJ. This enables self-supervision when the noise in the data is conditionally independent '
                           'between sets of dimensions.',
           'summary_source': 'citation_plan_claim_window',
           'answer_claim': 'Given a J-invariant function f (whose values on dimensions J do not depend on x restricted '
                           'to J), the proposition yields',
           'heading_path': '1. Introduction / Figure 1',
           'evidence_quote': '(a) The box represents the dimensions of the measurement x. J is a subset of the '
                             'dimensions, and f is a J-invariant function: it has the property that the value of f(x) '
                             'restricted to dimensions in J, f(x)J, does not depend on the value of x restricted to J, '
                             'xJ. This enables self-supervision when the noise in the data is conditionally '
                             'independent between sets of dimensions.',
           'evidence_source': 'verified_source_excerpt',
           'location_label': '1. Introduction / Figure 1 · p. 2 · paragraph',
           'support_relation': 'This citation reuses the source evidence actually supplied during answer generation '
                               'and matches the claim terms depend、dimensions、function、j-invariant.',
           'why_line': '',
           'block_id': 'blk_541194ce1299_00010',
           'anchor_id': 'p_00007',
           'anchor_kind': 'paragraph',
           'page_start': 2,
           'page_end': 2,
           'score': 31.454572943833735,
           'binding_status': 'grounded',
           'binding_confidence': 0.9,
           'binding_reason': 'This citation reuses the source evidence actually supplied during answer generation and '
                             'matches the claim terms depend、dimensions、function、j-invariant.',
           'binding_overlap_terms': ['depend',
                                     'dimensions',
                                     'function',
                                     'invariant',
                                     'j-invariant',
                                     'not',
                                     'proposition',
                                     'restricted',
                                     'the'],
           'card_kind': 'answer_evidence',
           'card_title': 'noise2self.pdf',
           'card_subtitle': '1. Introduction / Figure 1 · p. 2 · paragraph',
           'card_takeaway_label': 'Evidence focus',
           'card_takeaway': '',
           'card_claim_label': 'Answer point',
           'card_claim': 'Given a J-invariant function f (whose values on dimensions J do not depend on x restricted '
                         'to J), the proposition yields',
           'card_locator_label': 'Source location',
           'card_locator': '1. Introduction / Figure 1 · p. 2 · paragraph',
           'card_evidence_label': 'Source evidence',
           'card_evidence': '(a) The box represents the dimensions of the measurement x. J is a subset of the '
                            'dimensions, and f is a J-invariant function: it has the property that the value of f(x) '
                            'restricted to dimensions in J, f(x)J, does not depend on the value of x restricted to J, '
                            'xJ. This enables self-supervision when the noise in the data is conditionally independent '
                            'between sets of dimensions.',
           'card_context_summary': '',
           'card_reference_label': '',
           'card_reference_entry': '',
           'card_support_label': '',
           'card_support_explanation': '',
           'card_quality_label': 'Evidence matched',
           'card_quality_score': 0.9,
           'card_quality_flags': ['occurrence_specific_claim'],
           'card_warning': '',
           'card_flow': [],
           'system_b_trace_complete': False,
           'system_b_trace_score': 0.0,
           'system_b_trace_reason': '',
           'system_b_trace_flags': [],
           'system_b_trace_steps': [],
           'system_b_trace_answer': '',
           'system_b_trace_context': '',
           'system_b_trace_reference': '',
           'system_b_trace_locator': '',
           'system_b_trace_source': '',
           'citation_budget_key': 'plan:0c64baaff92ffcf448f9bca083b1742f0ce0b2c9',
           'occurrence_specific': True,
           'answer_claims': ['Conditional independence. The paper frames its method around "groups of features whose '
                             'noise is independent conditional on the true signal to predict one another".',
                             'Given a J-invariant function f (whose values on dimensions J do not depend on x '
                             'restricted to J), the proposition yields',
                             'Source-grounded detail: Unbiasedness means that for a fixed true signal, the noisy '
                             'measurement averages to that signal (no systematic offset), rather than every individual '
                             'measurement being noise-free. "Suppose x is an unbiased estimator of y".',
                             'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                             'measurement x is required to be an unbiased estimator of the true signal y.',
                             'The paper frames its method around "groups of features whose noise is independent '
                             'conditional on the true signal to predict one another".',
                             'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                             'measurement x is required to be an unbiased estimator of the true signal y .',
                             'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                             'measurement x is required to be an unbiased estimator of the true signal y [1].',
                             'This identity is what lets minimizing the self-supervised loss on the left also minimize '
                             'the supervised loss to y [1].',
                             '"Suppose x is an unbiased estimator of y" [1].',
                             'The paper frames its method around "groups of features whose noise is independent '
                             'conditional on the true signal to predict one another" .',
                             'The paper frames its method around "groups of features whose noise is independent '
                             'conditional on the true signal to predict one another" [1].',
                             'Given a J-invariant function f (whose values on dimensions J do not depend on x '
                             'restricted to J), the proposition yields [1]'],
           'evidence_pick_score': 10.45,
           'citation_plan_slot': True,
           'passage_bound_claims': ['Given a J-invariant function f (whose values on dimensions J do not depend on x '
                                    'restricted to J), the proposition yields [1]'],
           'compound_plan_evidence': False,
           'selection_reason': 'claim_source_passage',
           'strict_locate': True,
           'render_locale': 'en',
           'card_display_contract_version': 2,
           'card_visible_sections': ['evidence', 'locator'],
           'card_view': {'version': 2,
                         'route': 'system_a',
                         'kind': 'answer_evidence',
                         'header': {'kicker': 'Answer evidence',
                                    'title': 'noise2self.pdf',
                                    'subtitle': '1. Introduction / Figure 1 · p. 2 · paragraph'},
                         'sections': [{'id': 'evidence',
                                       'label': 'Source evidence',
                                       'text': '(a) The box represents the dimensions of the measurement x. J is a '
                                               'subset of the dimensions, and f is a J-invariant function: it has the '
                                               'property that the value of f(x) restricted to dimensions in J, f(x)J, '
                                               'does not depend on the value of x restricted to J, xJ. This enables '
                                               'self-supervision when the noise in the data is conditionally '
                                               'independent between sets of dimensions.',
                                       'kind': 'quote',
                                       'hint': '',
                                       'tone': ''},
                                      {'id': 'locator',
                                       'label': 'Source location',
                                       'text': '1. Introduction / Figure 1 · p. 2 · paragraph',
                                       'kind': 'locator',
                                       'hint': '',
                                       'tone': ''}],
                         'summary': '(a) The box represents the dimensions of the measurement x. J is a subset of the '
                                    'dimensions, and f is a J-invariant function: it has the property that the value '
                                    'of f(x) restricted to dimensions in J, f(x)J, does not depend on the value of x '
                                    'restricted to J, xJ. This enables self-supervision when the noise in the data is '
                                    'conditionally independent between sets of dimensions.',
                         'quality': {'label': 'Evidence matched',
                                     'score': 0.9,
                                     'flags': ['occurrence_specific_claim'],
                                     'warning': ''}},
           'metadata_export_acceptance': {'contract_version': 1,
                                          'quality_ok': False,
                                          'export_ready': False,
                                          'export_mode': '',
                                          'required_fields': ['source', 'title', 'authors', 'venue', 'year', 'doi'],
                                          'field_ready': {'source': True,
                                                          'title': True,
                                                          'authors': False,
                                                          'venue': False,
                                                          'year': False,
                                                          'doi': False},
                                          'missing_fields': ['authors', 'venue', 'year', 'doi'],
                                          'issue_codes': ['missing_authors',
                                                          'missing_venue',
                                                          'missing_year',
                                                          'missing_doi'],
                                          'score': 36,
                                          'doi': '',
                                          'summary': {'present': True,
                                                      'export_ready': True,
                                                      'status': 'grounded',
                                                      'score': 0,
                                                      'source': 'citation_plan_claim_window',
                                                      'provider': '',
                                                      'issues': []},
                                          'summary_export_ready': True,
                                          'summary_status': 'grounded'},
           'reader_evidence_quote': '**Figure 1.** (a) The box represents the dimensions of the measurement x. J is a '
                                    'subset of the dimensions, and f is a J-invariant function: it has the property '
                                    'that the value of f(x) restricted to dimensions in J, f(x)J, does not depend on '
                                    'the value of x restricted to J, xJ. This enables self-supervision when the noise '
                                    'in the data is conditionally independent between sets of dimensions. Here are 3 '
                                    'examples of dimension partitioning: (b) two independent image acquisitions, (c) '
                                    'independent pixels of a single image, (d) independently detected RNA molecules '
                                    'from a single cell.',
           'reader_evidence_source': 'verified_source_block',
           'source_excerpt_previous_source': 'citation_plan_claim_window',
           'answer_hit_num': 1,
           'original_num': 1,
           'answer_hit_linked_nums': [1],
           'display_num': 1},
  'cards': [{'num': 1,
             'anchor': 'kb-cite-569e8ef9ac-1',
             'source_name': 'noise2self.pdf',
             'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\r48\\markdown\\noise2self\\noise2self.en.md',
             'raw': 'Proposition 1. Suppose x is an unbiased estimator of y , i.e.',
             'title': '1. Introduction / J minimizing ( 1 ) satisfies',
             'authors': '',
             'venue': '',
             'year': '',
             'volume': '',
             'issue': '',
             'pages': '',
             'doi': '',
             'doi_url': '',
             'cite_fmt': '',
             'is_inpaper': False,
             'linked_nums': [1],
             'evidence_fingerprint': 'c9ed99495204f70aee98',
             'citation_route': 'system_a',
             'routing_reason': 'retrieval_hit',
             'routing_confidence': 0.9,
             'summary_line': 'Proposition 1. Suppose x is an unbiased estimator of y , i.e.',
             'summary_source': 'citation_plan_claim_window',
             'answer_claim': 'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                             'measurement x is required to be an unbiased estimator of the true signal y .',
             'heading_path': '1. Introduction / J minimizing ( 1 ) satisfies',
             'evidence_quote': 'Proposition 1. Suppose x is an unbiased estimator of y , i.e.',
             'evidence_source': 'verified_source_excerpt',
             'location_label': '1. Introduction / J minimizing ( 1 ) satisfies · p. 2 · paragraph',
             'support_relation': 'This citation reuses the source evidence actually supplied during answer generation '
                                 'and matches the claim terms estimator、i.e、proposition、suppose.',
             'why_line': '',
             'block_id': 'blk_541194ce1299_00041',
             'anchor_id': 'p_00031',
             'anchor_kind': 'paragraph',
             'page_start': 2,
             'page_end': 2,
             'score': 31.454572943833735,
             'binding_status': 'grounded',
             'binding_confidence': 0.9,
             'binding_reason': 'This citation reuses the source evidence actually supplied during answer generation '
                               'and matches the claim terms estimator、i.e、proposition、suppose.',
             'binding_overlap_terms': ['1', 'estimator', 'i.e', 'proposition', 'suppose', 'unbiased'],
             'card_kind': 'answer_evidence',
             'card_title': 'noise2self.pdf',
             'card_subtitle': '1. Introduction / J minimizing ( 1 ) satisfies · p. 2 · paragraph',
             'card_takeaway_label': 'Evidence focus',
             'card_takeaway': '',
             'card_claim_label': 'Answer point',
             'card_claim': 'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                           'measurement x is required to be an unbiased estimator of the true signal y .',
             'card_locator_label': 'Source location',
             'card_locator': '1. Introduction / J minimizing ( 1 ) satisfies · p. 2 · paragraph',
             'card_evidence_label': 'Source evidence',
             'card_evidence': 'Proposition 1. Suppose x is an unbiased estimator of y , i.e.',
             'card_context_summary': '',
             'card_reference_label': '',
             'card_reference_entry': '',
             'card_support_label': '',
             'card_support_explanation': '',
             'card_quality_label': 'Evidence matched',
             'card_quality_score': 0.9,
             'card_quality_flags': ['claim_duplicates_evidence'],
             'card_warning': '',
             'card_flow': [],
             'system_b_trace_complete': False,
             'system_b_trace_score': 0.0,
             'system_b_trace_reason': '',
             'system_b_trace_flags': [],
             'system_b_trace_steps': [],
             'system_b_trace_answer': '',
             'system_b_trace_context': '',
             'system_b_trace_reference': '',
             'system_b_trace_locator': '',
             'system_b_trace_source': '',
             'citation_budget_key': 'plan:29386f1aeef52b0b49213ad718ae9961e7e9e2b2',
             'occurrence_specific': False,
             'answer_claims': ['Conditional independence. The paper frames its method around "groups of features whose '
                               'noise is independent conditional on the true signal to predict one another".',
                               'Given a J-invariant function f (whose values on dimensions J do not depend on x '
                               'restricted to J), the proposition yields',
                               'Source-grounded detail: Unbiasedness means that for a fixed true signal, the noisy '
                               'measurement averages to that signal (no systematic offset), rather than every '
                               'individual measurement being noise-free. "Suppose x is an unbiased estimator of y".',
                               'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                               'measurement x is required to be an unbiased estimator of the true signal y.',
                               'The paper frames its method around "groups of features whose noise is independent '
                               'conditional on the true signal to predict one another".',
                               'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                               'measurement x is required to be an unbiased estimator of the true signal y .',
                               'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                               'measurement x is required to be an unbiased estimator of the true signal y [1].',
                               'This identity is what lets minimizing the self-supervised loss on the left also '
                               'minimize the supervised loss to y [1].',
                               '"Suppose x is an unbiased estimator of y" [1].',
                               'The paper frames its method around "groups of features whose noise is independent '
                               'conditional on the true signal to predict one another" .',
                               'The paper frames its method around "groups of features whose noise is independent '
                               'conditional on the true signal to predict one another" [1].',
                               'Given a J-invariant function f (whose values on dimensions J do not depend on x '
                               'restricted to J), the proposition yields [1]'],
             'evidence_pick_score': 12.45,
             'citation_plan_slot': True,
             'passage_bound_claims': ['Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so '
                                      'the measurement x is required to be an unbiased estimator of the true signal y '
                                      '[1].',
                                      '"Suppose x is an unbiased estimator of y" [1].'],
             'compound_plan_evidence': False,
             'selection_reason': 'prompt_contract_block',
             'strict_locate': True,
             'render_locale': 'en',
             'card_display_contract_version': 2,
             'card_visible_sections': ['evidence', 'locator'],
             'card_view': {'version': 2,
                           'route': 'system_a',
                           'kind': 'answer_evidence',
                           'header': {'kicker': 'Answer evidence',
                                      'title': 'noise2self.pdf',
                                      'subtitle': '1. Introduction / J minimizing ( 1 ) satisfies · p. 2 · paragraph'},
                           'sections': [{'id': 'evidence',
                                         'label': 'Source evidence',
                                         'text': 'Proposition 1. Suppose x is an unbiased estimator of y , i.e.',
                                         'kind': 'quote',
                                         'hint': '',
                                         'tone': ''},
                                        {'id': 'locator',
                                         'label': 'Source location',
                                         'text': '1. Introduction / J minimizing ( 1 ) satisfies · p. 2 · paragraph',
                                         'kind': 'locator',
                                         'hint': '',
                                         'tone': ''}],
                           'summary': 'Proposition 1. Suppose x is an unbiased estimator of y , i.e.',
                           'quality': {'label': 'Evidence matched',
                                       'score': 0.9,
                                       'flags': ['claim_duplicates_evidence'],
                                       'warning': ''}},
             'metadata_export_acceptance': {'contract_version': 1,
                                            'quality_ok': False,
                                            'export_ready': False,
                                            'export_mode': '',
                                            'required_fields': ['source', 'title', 'authors', 'venue', 'year', 'doi'],
                                            'field_ready': {'source': True,
                                                            'title': True,
                                                            'authors': False,
                                                            'venue': False,
                                                            'year': False,
                                                            'doi': False},
                                            'missing_fields': ['authors', 'venue', 'year', 'doi'],
                                            'issue_codes': ['missing_authors',
                                                            'missing_venue',
                                                            'missing_year',
                                                            'missing_doi'],
                                            'score': 36,
                                            'doi': '',
                                            'summary': {'present': True,
                                                        'export_ready': True,
                                                        'status': 'grounded',
                                                        'score': 0,
                                                        'source': 'citation_plan_claim_window',
                                                        'provider': '',
                                                        'issues': []},
                                            'summary_export_ready': True,
                                            'summary_status': 'grounded'},
             'reader_evidence_quote': 'Proposition 1. Suppose x is an unbiased estimator of y , i.e.',
             'reader_evidence_source': 'verified_source_block',
             'citation_plan_evidence_selection_reason': 'prompt_contract_block',
             'source_excerpt_previous_source': 'citation_plan_claim_window',
             'answer_hit_num': 1,
             'original_num': 1,
             'answer_hit_linked_nums': [1],
             'display_num': 1},
            {'num': 1,
             'anchor': 'kb-cite-246f01cdd9-1',
             'source_name': 'noise2self.pdf',
             'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\r48\\markdown\\noise2self\\noise2self.en.md',
             'raw': 'In this paper, we propose a framework for blind denoising based on self-supervision . We use '
                    'groups of features whose noise is independent conditional on the true signal to predict one '
                    'another. This allows us to learn denoising functions from single noisy measurements of each '
                    'object, with performance close to that of supervised methods.',
             'title': '1. Introduction',
             'authors': '',
             'venue': '',
             'year': '',
             'volume': '',
             'issue': '',
             'pages': '',
             'doi': '',
             'doi_url': '',
             'cite_fmt': '',
             'is_inpaper': False,
             'linked_nums': [1],
             'evidence_fingerprint': '734abd47fd805ce0ec52',
             'citation_route': 'system_a',
             'routing_reason': 'retrieval_hit',
             'routing_confidence': 0.9,
             'summary_line': 'In this paper, we propose a framework for blind denoising based on self-supervision . We '
                             'use groups of features whose noise is independent conditional on the true signal to '
                             'predict one another. This allows us to learn denoising functions from single noisy '
                             'measurements of each object, with performance close to that of supervised methods.',
             'summary_source': 'citation_plan_claim_window',
             'answer_claim': 'The paper frames its method around "groups of features whose noise is independent '
                             'conditional on the true signal to predict one another" .',
             'heading_path': '1. Introduction',
             'evidence_quote': 'In this paper, we propose a framework for blind denoising based on self-supervision . '
                               'We use groups of features whose noise is independent conditional on the true signal to '
                               'predict one another. This allows us to learn denoising functions from single noisy '
                               'measurements of each object, with performance close to that of supervised methods.',
             'evidence_source': 'verified_source_excerpt',
             'location_label': '1. Introduction · p. 1 · paragraph',
             'support_relation': 'This citation reuses the source evidence actually supplied during answer generation '
                                 'and matches the claim terms another、conditional、features、groups.',
             'why_line': '',
             'block_id': 'blk_541194ce1299_00007',
             'anchor_id': 'p_00005',
             'anchor_kind': 'paragraph',
             'page_start': 1,
             'page_end': 1,
             'score': 31.454572943833735,
             'binding_status': 'grounded',
             'binding_confidence': 0.9,
             'binding_reason': 'This citation reuses the source evidence actually supplied during answer generation '
                               'and matches the claim terms another、conditional、features、groups.',
             'binding_overlap_terms': ['another',
                                       'conditional',
                                       'features',
                                       'groups',
                                       'independent',
                                       'noise',
                                       'one',
                                       'predict',
                                       'signal',
                                       'the',
                                       'true',
                                       'whose'],
             'card_kind': 'answer_evidence',
             'card_title': 'noise2self.pdf',
             'card_subtitle': '1. Introduction · p. 1 · paragraph',
             'card_takeaway_label': 'Evidence focus',
             'card_takeaway': '',
             'card_claim_label': 'Answer point',
             'card_claim': 'The paper frames its method around "groups of features whose noise is independent '
                           'conditional on the true signal to predict one another" .',
             'card_locator_label': 'Source location',
             'card_locator': '1. Introduction · p. 1 · paragraph',
             'card_evidence_label': 'Source evidence',
             'card_evidence': 'In this paper, we propose a framework for blind denoising based on self-supervision . '
                              'We use groups of features whose noise is independent conditional on the true signal to '
                              'predict one another. This allows us to learn denoising functions from single noisy '
                              'measurements of each object, with performance close to that of supervised methods.',
             'card_context_summary': '',
             'card_reference_label': '',
             'card_reference_entry': '',
             'card_support_label': '',
             'card_support_explanation': '',
             'card_quality_label': 'Evidence matched',
             'card_quality_score': 0.9,
             'card_quality_flags': ['occurrence_specific_claim'],
             'card_warning': '',
             'card_flow': [],
             'system_b_trace_complete': False,
             'system_b_trace_score': 0.0,
             'system_b_trace_reason': '',
             'system_b_trace_flags': [],
             'system_b_trace_steps': [],
             'system_b_trace_answer': '',
             'system_b_trace_context': '',
             'system_b_trace_reference': '',
             'system_b_trace_locator': '',
             'system_b_trace_source': '',
             'citation_budget_key': 'plan:2123b4c07b952377e0d7fbe127cc82898e240e6d',
             'occurrence_specific': True,
             'answer_claims': ['Conditional independence. The paper frames its method around "groups of features whose '
                               'noise is independent conditional on the true signal to predict one another".',
                               'Given a J-invariant function f (whose values on dimensions J do not depend on x '
                               'restricted to J), the proposition yields',
                               'Source-grounded detail: Unbiasedness means that for a fixed true signal, the noisy '
                               'measurement averages to that signal (no systematic offset), rather than every '
                               'individual measurement being noise-free. "Suppose x is an unbiased estimator of y".',
                               'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                               'measurement x is required to be an unbiased estimator of the true signal y.',
                               'The paper frames its method around "groups of features whose noise is independent '
                               'conditional on the true signal to predict one another".',
                               'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                               'measurement x is required to be an unbiased estimator of the true signal y .',
                               'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                               'measurement x is required to be an unbiased estimator of the true signal y [1].',
                               'This identity is what lets minimizing the self-supervised loss on the left also '
                               'minimize the supervised loss to y [1].',
                               '"Suppose x is an unbiased estimator of y" [1].',
                               'The paper frames its method around "groups of features whose noise is independent '
                               'conditional on the true signal to predict one another" .',
                               'The paper frames its method around "groups of features whose noise is independent '
                               'conditional on the true signal to predict one another" [1].',
                               'Given a J-invariant function f (whose values on dimensions J do not depend on x '
                               'restricted to J), the proposition yields [1]'],
             'evidence_pick_score': 12.45,
             'citation_plan_slot': True,
             'passage_bound_claims': ['The paper frames its method around "groups of features whose noise is '
                                      'independent conditional on the true signal to predict one another" [1].'],
             'compound_plan_evidence': False,
             'selection_reason': 'claim_source_passage',
             'strict_locate': True,
             'render_locale': 'en',
             'card_display_contract_version': 2,
             'card_visible_sections': ['evidence', 'locator'],
             'card_view': {'version': 2,
                           'route': 'system_a',
                           'kind': 'answer_evidence',
                           'header': {'kicker': 'Answer evidence',
                                      'title': 'noise2self.pdf',
                                      'subtitle': '1. Introduction · p. 1 · paragraph'},
                           'sections': [{'id': 'evidence',
                                         'label': 'Source evidence',
                                         'text': 'In this paper, we propose a framework for blind denoising based on '
                                                 'self-supervision . We use groups of features whose noise is '
                                                 'independent conditional on the true signal to predict one another. '
                                                 'This allows us to learn denoising functions from single noisy '
                                                 'measurements of each object, with performance close to that of '
                                                 'supervised methods.',
                                         'kind': 'quote',
                                         'hint': '',
                                         'tone': ''},
                                        {'id': 'locator',
                                         'label': 'Source location',
                                         'text': '1. Introduction · p. 1 · paragraph',
                                         'kind': 'locator',
                                         'hint': '',
                                         'tone': ''}],
                           'summary': 'In this paper, we propose a framework for blind denoising based on '
                                      'self-supervision . We use groups of features whose noise is independent '
                                      'conditional on the true signal to predict one another. This allows us to learn '
                                      'denoising functions from single noisy measurements of each object, with '
                                      'performance close to that of supervised methods.',
                           'quality': {'label': 'Evidence matched',
                                       'score': 0.9,
                                       'flags': ['occurrence_specific_claim'],
                                       'warning': ''}},
             'metadata_export_acceptance': {'contract_version': 1,
                                            'quality_ok': False,
                                            'export_ready': False,
                                            'export_mode': '',
                                            'required_fields': ['source', 'title', 'authors', 'venue', 'year', 'doi'],
                                            'field_ready': {'source': True,
                                                            'title': True,
                                                            'authors': False,
                                                            'venue': False,
                                                            'year': False,
                                                            'doi': False},
                                            'missing_fields': ['authors', 'venue', 'year', 'doi'],
                                            'issue_codes': ['missing_authors',
                                                            'missing_venue',
                                                            'missing_year',
                                                            'missing_doi'],
                                            'score': 36,
                                            'doi': '',
                                            'summary': {'present': True,
                                                        'export_ready': True,
                                                        'status': 'grounded',
                                                        'score': 0,
                                                        'source': 'citation_plan_claim_window',
                                                        'provider': '',
                                                        'issues': []},
                                            'summary_export_ready': True,
                                            'summary_status': 'grounded'},
             'reader_evidence_quote': 'In this paper, we propose a framework for blind denoising based on '
                                      'self-supervision . We use groups of features whose noise is independent '
                                      'conditional on the true signal to predict one another. This allows us to learn '
                                      'denoising functions from single noisy measurements of each object, with '
                                      'performance close to that of supervised methods. The same approach can also be '
                                      'used to calibrate traditional image denoising methods such as median filters '
                                      'and non-local means,',
             'reader_evidence_source': 'verified_source_block',
             'source_excerpt_previous_source': 'citation_plan_claim_window',
             'answer_hit_num': 1,
             'original_num': 1,
             'answer_hit_linked_nums': [1],
             'display_num': 1},
            {'num': 1,
             'anchor': 'kb-cite-464953aa76-1',
             'source_name': 'noise2self.pdf',
             'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\r48\\markdown\\noise2self\\noise2self.en.md',
             'raw': '(a) The box represents the dimensions of the measurement x. J is a subset of the dimensions, and '
                    'f is a J-invariant function: it has the property that the value of f(x) restricted to dimensions '
                    'in J, f(x)J, does not depend on the value of x restricted to J, xJ. This enables self-supervision '
                    'when the noise in the data is conditionally independent between sets of dimensions.',
             'title': '1. Introduction / Figure 1',
             'authors': '',
             'venue': '',
             'year': '',
             'volume': '',
             'issue': '',
             'pages': '',
             'doi': '',
             'doi_url': '',
             'cite_fmt': '',
             'is_inpaper': False,
             'linked_nums': [1],
             'evidence_fingerprint': 'c662c6847cde0070d0c1',
             'citation_route': 'system_a',
             'routing_reason': 'retrieval_hit',
             'routing_confidence': 0.9,
             'summary_line': '(a) The box represents the dimensions of the measurement x. J is a subset of the '
                             'dimensions, and f is a J-invariant function: it has the property that the value of f(x) '
                             'restricted to dimensions in J, f(x)J, does not depend on the value of x restricted to J, '
                             'xJ. This enables self-supervision when the noise in the data is conditionally '
                             'independent between sets of dimensions.',
             'summary_source': 'citation_plan_claim_window',
             'answer_claim': 'Given a J-invariant function f (whose values on dimensions J do not depend on x '
                             'restricted to J), the proposition yields',
             'heading_path': '1. Introduction / Figure 1',
             'evidence_quote': '(a) The box represents the dimensions of the measurement x. J is a subset of the '
                               'dimensions, and f is a J-invariant function: it has the property that the value of '
                               'f(x) restricted to dimensions in J, f(x)J, does not depend on the value of x '
                               'restricted to J, xJ. This enables self-supervision when the noise in the data is '
                               'conditionally independent between sets of dimensions.',
             'evidence_source': 'verified_source_excerpt',
             'location_label': '1. Introduction / Figure 1 · p. 2 · paragraph',
             'support_relation': 'This citation reuses the source evidence actually supplied during answer generation '
                                 'and matches the claim terms depend、dimensions、function、j-invariant.',
             'why_line': '',
             'block_id': 'blk_541194ce1299_00010',
             'anchor_id': 'p_00007',
             'anchor_kind': 'paragraph',
             'page_start': 2,
             'page_end': 2,
             'score': 31.454572943833735,
             'binding_status': 'grounded',
             'binding_confidence': 0.9,
             'binding_reason': 'This citation reuses the source evidence actually supplied during answer generation '
                               'and matches the claim terms depend、dimensions、function、j-invariant.',
             'binding_overlap_terms': ['depend',
                                       'dimensions',
                                       'function',
                                       'invariant',
                                       'j-invariant',
                                       'not',
                                       'proposition',
                                       'restricted',
                                       'the'],
             'card_kind': 'answer_evidence',
             'card_title': 'noise2self.pdf',
             'card_subtitle': '1. Introduction / Figure 1 · p. 2 · paragraph',
             'card_takeaway_label': 'Evidence focus',
             'card_takeaway': '',
             'card_claim_label': 'Answer point',
             'card_claim': 'Given a J-invariant function f (whose values on dimensions J do not depend on x restricted '
                           'to J), the proposition yields',
             'card_locator_label': 'Source location',
             'card_locator': '1. Introduction / Figure 1 · p. 2 · paragraph',
             'card_evidence_label': 'Source evidence',
             'card_evidence': '(a) The box represents the dimensions of the measurement x. J is a subset of the '
                              'dimensions, and f is a J-invariant function: it has the property that the value of f(x) '
                              'restricted to dimensions in J, f(x)J, does not depend on the value of x restricted to '
                              'J, xJ. This enables self-supervision when the noise in the data is conditionally '
                              'independent between sets of dimensions.',
             'card_context_summary': '',
             'card_reference_label': '',
             'card_reference_entry': '',
             'card_support_label': '',
             'card_support_explanation': '',
             'card_quality_label': 'Evidence matched',
             'card_quality_score': 0.9,
             'card_quality_flags': ['occurrence_specific_claim'],
             'card_warning': '',
             'card_flow': [],
             'system_b_trace_complete': False,
             'system_b_trace_score': 0.0,
             'system_b_trace_reason': '',
             'system_b_trace_flags': [],
             'system_b_trace_steps': [],
             'system_b_trace_answer': '',
             'system_b_trace_context': '',
             'system_b_trace_reference': '',
             'system_b_trace_locator': '',
             'system_b_trace_source': '',
             'citation_budget_key': 'plan:0c64baaff92ffcf448f9bca083b1742f0ce0b2c9',
             'occurrence_specific': True,
             'answer_claims': ['Conditional independence. The paper frames its method around "groups of features whose '
                               'noise is independent conditional on the true signal to predict one another".',
                               'Given a J-invariant function f (whose values on dimensions J do not depend on x '
                               'restricted to J), the proposition yields',
                               'Source-grounded detail: Unbiasedness means that for a fixed true signal, the noisy '
                               'measurement averages to that signal (no systematic offset), rather than every '
                               'individual measurement being noise-free. "Suppose x is an unbiased estimator of y".',
                               'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                               'measurement x is required to be an unbiased estimator of the true signal y.',
                               'The paper frames its method around "groups of features whose noise is independent '
                               'conditional on the true signal to predict one another".',
                               'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                               'measurement x is required to be an unbiased estimator of the true signal y .',
                               'Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." — so the '
                               'measurement x is required to be an unbiased estimator of the true signal y [1].',
                               'This identity is what lets minimizing the self-supervised loss on the left also '
                               'minimize the supervised loss to y [1].',
                               '"Suppose x is an unbiased estimator of y" [1].',
                               'The paper frames its method around "groups of features whose noise is independent '
                               'conditional on the true signal to predict one another" .',
                               'The paper frames its method around "groups of features whose noise is independent '
                               'conditional on the true signal to predict one another" [1].',
                               'Given a J-invariant function f (whose values on dimensions J do not depend on x '
                               'restricted to J), the proposition yields [1]'],
             'evidence_pick_score': 10.45,
             'citation_plan_slot': True,
             'passage_bound_claims': ['Given a J-invariant function f (whose values on dimensions J do not depend on x '
                                      'restricted to J), the proposition yields [1]'],
             'compound_plan_evidence': False,
             'selection_reason': 'claim_source_passage',
             'strict_locate': True,
             'render_locale': 'en',
             'card_display_contract_version': 2,
             'card_visible_sections': ['evidence', 'locator'],
             'card_view': {'version': 2,
                           'route': 'system_a',
                           'kind': 'answer_evidence',
                           'header': {'kicker': 'Answer evidence',
                                      'title': 'noise2self.pdf',
                                      'subtitle': '1. Introduction / Figure 1 · p. 2 · paragraph'},
                           'sections': [{'id': 'evidence',
                                         'label': 'Source evidence',
                                         'text': '(a) The box represents the dimensions of the measurement x. J is a '
                                                 'subset of the dimensions, and f is a J-invariant function: it has '
                                                 'the property that the value of f(x) restricted to dimensions in J, '
                                                 'f(x)J, does not depend on the value of x restricted to J, xJ. This '
                                                 'enables self-supervision when the noise in the data is conditionally '
                                                 'independent between sets of dimensions.',
                                         'kind': 'quote',
                                         'hint': '',
                                         'tone': ''},
                                        {'id': 'locator',
                                         'label': 'Source location',
                                         'text': '1. Introduction / Figure 1 · p. 2 · paragraph',
                                         'kind': 'locator',
                                         'hint': '',
                                         'tone': ''}],
                           'summary': '(a) The box represents the dimensions of the measurement x. J is a subset of '
                                      'the dimensions, and f is a J-invariant function: it has the property that the '
                                      'value of f(x) restricted to dimensions in J, f(x)J, does not depend on the '
                                      'value of x restricted to J, xJ. This enables self-supervision when the noise in '
                                      'the data is conditionally independent between sets of dimensions.',
                           'quality': {'label': 'Evidence matched',
                                       'score': 0.9,
                                       'flags': ['occurrence_specific_claim'],
                                       'warning': ''}},
             'metadata_export_acceptance': {'contract_version': 1,
                                            'quality_ok': False,
                                            'export_ready': False,
                                            'export_mode': '',
                                            'required_fields': ['source', 'title', 'authors', 'venue', 'year', 'doi'],
                                            'field_ready': {'source': True,
                                                            'title': True,
                                                            'authors': False,
                                                            'venue': False,
                                                            'year': False,
                                                            'doi': False},
                                            'missing_fields': ['authors', 'venue', 'year', 'doi'],
                                            'issue_codes': ['missing_authors',
                                                            'missing_venue',
                                                            'missing_year',
                                                            'missing_doi'],
                                            'score': 36,
                                            'doi': '',
                                            'summary': {'present': True,
                                                        'export_ready': True,
                                                        'status': 'grounded',
                                                        'score': 0,
                                                        'source': 'citation_plan_claim_window',
                                                        'provider': '',
                                                        'issues': []},
                                            'summary_export_ready': True,
                                            'summary_status': 'grounded'},
             'reader_evidence_quote': '**Figure 1.** (a) The box represents the dimensions of the measurement x. J is '
                                      'a subset of the dimensions, and f is a J-invariant function: it has the '
                                      'property that the value of f(x) restricted to dimensions in J, f(x)J, does not '
                                      'depend on the value of x restricted to J, xJ. This enables self-supervision '
                                      'when the noise in the data is conditionally independent between sets of '
                                      'dimensions. Here are 3 examples of dimension partitioning: (b) two independent '
                                      'image acquisitions, (c) independent pixels of a single image, (d) independently '
                                      'detected RNA molecules from a single cell.',
             'reader_evidence_source': 'verified_source_block',
             'source_excerpt_previous_source': 'citation_plan_claim_window',
             'answer_hit_num': 1,
             'original_num': 1,
             'answer_hit_linked_nums': [1],
             'display_num': 1}]},
 {'dataset': 'original24',
  'mode': 'hybrid_local',
  'id': 'pair-n2v-n2s-noise',
  'body': '**不能这样推断。** 两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 [1](#kb-cite-640b3f503a-2 "source: '
          'noise2self.pdf | ref 2 | 1. Introduction") [2](#kb-cite-29b1d8d9c5-1 "source: noise2void.pdf | ref 1 | '
          'Noise2Void - Learning Denoising from Single Noisy Images / 1 Introduction")。\n'
          '\n'
          '## Noise2Void - Learning Denoising from Single Noisy Images\n'
          '- Noise2Void 明确列出两条统计假设：信号 $s$ 不是逐像素独立的，且噪声 $n$ 在给定信号 $s$ 的条件下是逐像素独立的 [2](#kb-cite-29b1d8d9c5-1 "source: '
          'noise2void.pdf | ref 1 | Noise2Void - Learning Denoising from Single Noisy Images / 1 Introduction")。\n'
          '\n'
          '**Noise2Self 的独立性要求** \n'
          '- Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性 [1](#kb-cite-a901944009-2 "source: noise2self.pdf | '
          'ref 2 | Abstract")。\n'
          '- 引言中的表述是：使用“噪声在给定真实信号下条件独立”的特征组来互相预测 [1](#kb-cite-640b3f503a-2 "source: noise2self.pdf | ref 2 | 1. '
          'Introduction")。\n'
          '\n'
          '**结论与阅读建议**\n'
          '因此它们并不声称能处理任意相关噪声 [1](#kb-cite-640b3f503a-2 "source: noise2self.pdf | ref 2 | 1. Introduction")。\n'
          '- 若关心相关噪声下的适用边界，建议直接查阅 Noise2Void 第 1 节的假设陈述与第 3.3 节关于盲点网络为何无法学恒等映射的论证，以及 Noise2Self 摘要与第 1 '
          '节对“唯一假设”的表述，确认其条件独立的具体形式。',
  'body_sha256': 'd243e127f3e5cb9ce070ee67419ddad1773986e83821b9675b6862f5d4762434',
  'start': 844,
  'end': 921,
  'card': {'num': 1,
           'anchor': 'kb-cite-640b3f503a-2',
           'source_name': 'noise2self.pdf',
           'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\r48\\markdown\\noise2self\\noise2self.en.md',
           'raw': 'In this paper, we propose a framework for blind denoising based on self-supervision . We use groups '
                  'of features whose noise is independent conditional on the true signal to predict one another. This '
                  'allows us to learn denoising functions from single noisy measurements of each object, with '
                  'performance close to that of supervised methods.',
           'title': '1. Introduction',
           'authors': '',
           'venue': '',
           'year': '',
           'volume': '',
           'issue': '',
           'pages': '',
           'doi': '',
           'doi_url': '',
           'cite_fmt': '',
           'is_inpaper': False,
           'linked_nums': [1],
           'evidence_fingerprint': '734abd47fd805ce0ec52',
           'citation_route': 'system_a',
           'routing_reason': 'retrieval_hit',
           'routing_confidence': 0.9,
           'summary_line': 'In this paper, we propose a framework for blind denoising based on self-supervision . We '
                           'use groups of features whose noise is independent conditional on the true signal to '
                           'predict one another. This allows us to learn denoising functions from single noisy '
                           'measurements of each object, with performance close to that of supervised methods.',
           'summary_source': 'citation_plan_claim_window',
           'answer_claim': '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 。',
           'heading_path': '1. Introduction',
           'evidence_quote': 'In this paper, we propose a framework for blind denoising based on self-supervision . We '
                             'use groups of features whose noise is independent conditional on the true signal to '
                             'predict one another. This allows us to learn denoising functions from single noisy '
                             'measurements of each object, with performance close to that of supervised methods.',
           'evidence_source': 'verified_source_excerpt',
           'location_label': '1. Introduction · p. 1 · paragraph',
           'support_relation': '该引用复用生成回答时实际提供的原文证据，且与答案中的关键词一致。',
           'why_line': '',
           'block_id': 'blk_541194ce1299_00007',
           'anchor_id': 'p_00005',
           'anchor_kind': 'paragraph',
           'page_start': 1,
           'page_end': 1,
           'score': 20.784303947519103,
           'binding_status': 'grounded',
           'binding_confidence': 0.9,
           'binding_reason': '该引用复用生成回答时实际提供的原文证据，且与答案中的关键词一致。',
           'binding_overlap_terms': ['conditional', 'independent', 'noise', 'noisy', 'signal'],
           'card_kind': 'answer_evidence',
           'card_title': 'noise2self.pdf',
           'card_subtitle': '1. Introduction · p. 1 · paragraph',
           'card_takeaway_label': '证据重点',
           'card_takeaway': '',
           'card_claim_label': '答案要点',
           'card_claim': '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 。',
           'card_locator_label': '原文位置',
           'card_locator': '1. Introduction · p. 1 · paragraph',
           'card_evidence_label': '原文证据',
           'card_evidence': 'In this paper, we propose a framework for blind denoising based on self-supervision . We '
                            'use groups of features whose noise is independent conditional on the true signal to '
                            'predict one another. This allows us to learn denoising functions from single noisy '
                            'measurements of each object, with performance close to that of supervised methods.',
           'card_context_summary': '',
           'card_reference_label': '',
           'card_reference_entry': '',
           'card_support_label': '',
           'card_support_explanation': '',
           'card_quality_label': '证据匹配',
           'card_quality_score': 0.9,
           'card_quality_flags': ['occurrence_specific_claim'],
           'card_warning': '',
           'card_flow': [],
           'system_b_trace_complete': False,
           'system_b_trace_score': 0.0,
           'system_b_trace_reason': '',
           'system_b_trace_flags': [],
           'system_b_trace_steps': [],
           'system_b_trace_answer': '',
           'system_b_trace_context': '',
           'system_b_trace_reference': '',
           'system_b_trace_locator': '',
           'system_b_trace_source': '',
           'citation_budget_key': 'plan:2123b4c07b952377e0d7fbe127cc82898e240e6d',
           'occurrence_specific': True,
           'answer_claims': ['Noise2Self 的独立性要求 - Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性。 - '
                             '引言中的表述是：使用“噪声在给定真实信号下条件独立”的特征组来互相预测。',
                             '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立。',
                             'Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性。',
                             '引言中的表述是：使用“噪声在给定真实信号下条件独立”的特征组来互相预测。',
                             '因此它们并不声称能处理任意相关噪声。',
                             '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 。',
                             '** 两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 [2]。',
                             '- 引言中的表述是：使用“噪声在给定真实信号下条件独立”的特征组来互相预测 [2]。',
                             '因此它们并不声称能处理任意相关噪声 [2]。',
                             'Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性 。',
                             '- Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性 [2]。'],
           'evidence_pick_score': 8.45,
           'citation_plan_slot': True,
           'passage_bound_claims': ['两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 [2]。',
                                    '引言中的表述是：使用“噪声在给定真实信号下条件独立”的特征组来互相预测 [2]。',
                                    '因此它们并不声称能处理任意相关噪声 [2]。'],
           'compound_plan_evidence': False,
           'selection_reason': 'prompt_contract_block',
           'strict_locate': True,
           'render_locale': 'zh',
           'card_display_contract_version': 2,
           'card_visible_sections': ['evidence', 'locator'],
           'card_view': {'version': 2,
                         'route': 'system_a',
                         'kind': 'answer_evidence',
                         'header': {'kicker': '答案依据',
                                    'title': 'noise2self.pdf',
                                    'subtitle': '1. Introduction · p. 1 · paragraph'},
                         'sections': [{'id': 'evidence',
                                       'label': '原文证据',
                                       'text': 'In this paper, we propose a framework for blind denoising based on '
                                               'self-supervision . We use groups of features whose noise is '
                                               'independent conditional on the true signal to predict one another. '
                                               'This allows us to learn denoising functions from single noisy '
                                               'measurements of each object, with performance close to that of '
                                               'supervised methods.',
                                       'kind': 'quote',
                                       'hint': '',
                                       'tone': ''},
                                      {'id': 'locator',
                                       'label': '原文位置',
                                       'text': '1. Introduction · p. 1 · paragraph',
                                       'kind': 'locator',
                                       'hint': '',
                                       'tone': ''}],
                         'summary': 'In this paper, we propose a framework for blind denoising based on '
                                    'self-supervision . We use groups of features whose noise is independent '
                                    'conditional on the true signal to predict one another. This allows us to learn '
                                    'denoising functions from single noisy measurements of each object, with '
                                    'performance close to that of supervised methods.',
                         'quality': {'label': '证据匹配',
                                     'score': 0.9,
                                     'flags': ['occurrence_specific_claim'],
                                     'warning': ''}},
           'metadata_export_acceptance': {'contract_version': 1,
                                          'quality_ok': False,
                                          'export_ready': False,
                                          'export_mode': '',
                                          'required_fields': ['source', 'title', 'authors', 'venue', 'year', 'doi'],
                                          'field_ready': {'source': True,
                                                          'title': True,
                                                          'authors': False,
                                                          'venue': False,
                                                          'year': False,
                                                          'doi': False},
                                          'missing_fields': ['authors', 'venue', 'year', 'doi'],
                                          'issue_codes': ['missing_authors',
                                                          'missing_venue',
                                                          'missing_year',
                                                          'missing_doi'],
                                          'score': 36,
                                          'doi': '',
                                          'summary': {'present': True,
                                                      'export_ready': True,
                                                      'status': 'grounded',
                                                      'score': 0,
                                                      'source': 'citation_plan_claim_window',
                                                      'provider': '',
                                                      'issues': []},
                                          'summary_export_ready': True,
                                          'summary_status': 'grounded'},
           'reader_evidence_quote': 'In this paper, we propose a framework for blind denoising based on '
                                    'self-supervision . We use groups of features whose noise is independent '
                                    'conditional on the true signal to predict one another. This allows us to learn '
                                    'denoising functions from single noisy measurements of each object, with '
                                    'performance close to that of supervised methods. The same approach can also be '
                                    'used to calibrate traditional image denoising methods such as median filters and '
                                    'non-local means,',
           'reader_evidence_source': 'verified_source_block',
           'citation_plan_evidence_selection_reason': 'prompt_contract_block',
           'source_excerpt_previous_source': 'citation_plan_claim_window',
           'answer_hit_num': 2,
           'original_num': 2,
           'answer_hit_linked_nums': [2],
           'display_num': 1},
  'cards': [{'num': 2,
             'anchor': 'kb-cite-29b1d8d9c5-1',
             'source_name': 'noise2void.pdf',
             'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\r48\\markdown\\noise2void\\noise2void.en.md',
             'raw': 'In this work we make two simple statistical assumptions: ( i ) the signal s is not pixel-wise '
                    'independent, ( ii ) the noise n is conditionally pixel-wise independent given the signal s .',
             'title': 'Noise2Void - Learning Denoising from Single Noisy Images / 1 Introduction',
             'authors': '',
             'venue': '',
             'year': '',
             'volume': '',
             'issue': '',
             'pages': '',
             'doi': '',
             'doi_url': '',
             'cite_fmt': '',
             'is_inpaper': False,
             'linked_nums': [2],
             'evidence_fingerprint': 'b700d1db7b5f82861df6',
             'citation_route': 'system_a',
             'routing_reason': 'retrieval_hit',
             'routing_confidence': 0.9,
             'summary_line': 'In this work we make two simple statistical assumptions: ( i ) the signal s is not '
                             'pixel-wise independent, ( ii ) the noise n is conditionally pixel-wise independent given '
                             'the signal s .',
             'summary_source': 'citation_plan_claim_window',
             'answer_claim': '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 。',
             'heading_path': 'Noise2Void - Learning Denoising from Single Noisy Images / 1 Introduction',
             'evidence_quote': 'In this work we make two simple statistical assumptions: ( i ) the signal s is not '
                               'pixel-wise independent, ( ii ) the noise n is conditionally pixel-wise independent '
                               'given the signal s .',
             'evidence_source': 'verified_source_excerpt',
             'location_label': 'Noise2Void - Learning Denoising from Single Noisy Images / 1 Introduction · p. 2 · '
                               'paragraph',
             'support_relation': '该引用复用生成回答时实际提供的原文证据，且与答案中的关键词一致。',
             'why_line': '',
             'block_id': 'blk_70f5d5390748_00013',
             'anchor_id': 'p_00007',
             'anchor_kind': 'paragraph',
             'page_start': 2,
             'page_end': 2,
             'score': 25.020787686936178,
             'binding_status': 'grounded',
             'binding_confidence': 0.9,
             'binding_reason': '该引用复用生成回答时实际提供的原文证据，且与答案中的关键词一致。',
             'binding_overlap_terms': ['independent', 'noise', 'noise2void', 'noisy', 'not', 'pixel', 'signal', 'wise'],
             'card_kind': 'answer_evidence',
             'card_title': 'noise2void.pdf',
             'card_subtitle': 'Learning Denoising from Single Noisy Images / 1 Introduction · p. 2 · paragraph',
             'card_takeaway_label': '证据重点',
             'card_takeaway': '',
             'card_claim_label': '答案要点',
             'card_claim': '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 。',
             'card_locator_label': '原文位置',
             'card_locator': 'Learning Denoising from Single Noisy Images / 1 Introduction · p. 2 · paragraph',
             'card_evidence_label': '原文证据',
             'card_evidence': 'In this work we make two simple statistical assumptions: ( i ) the signal s is not '
                              'pixel-wise independent, ( ii ) the noise n is conditionally pixel-wise independent '
                              'given the signal s .',
             'card_context_summary': '',
             'card_reference_label': '',
             'card_reference_entry': '',
             'card_support_label': '',
             'card_support_explanation': '',
             'card_quality_label': '证据匹配',
             'card_quality_score': 0.9,
             'card_quality_flags': ['occurrence_specific_claim'],
             'card_warning': '',
             'card_flow': [],
             'system_b_trace_complete': False,
             'system_b_trace_score': 0.0,
             'system_b_trace_reason': '',
             'system_b_trace_flags': [],
             'system_b_trace_steps': [],
             'system_b_trace_answer': '',
             'system_b_trace_context': '',
             'system_b_trace_reference': '',
             'system_b_trace_locator': '',
             'system_b_trace_source': '',
             'citation_budget_key': 'plan:c66b0b385e11392a4f4b6585eadfe17c5f043473',
             'occurrence_specific': True,
             'answer_claims': ['Noise2Void 明确列出两条统计假设：信号 $s$ 不是逐像素独立的，且噪声 $n$ 在给定信号 $s$ 的条件下是逐像素独立的。',
                               '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立。',
                               '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 。',
                               '- Noise2Void 明确列出两条统计假设：信号 $s$ 不是逐像素独立的，且噪声 $n$ 在给定信号 $s$ 的条件下是逐像素独立的 [1]。'],
             'evidence_pick_score': 9.049999999999999,
             'citation_plan_slot': True,
             'passage_bound_claims': ['Noise2Void 明确列出两条统计假设：信号 $s$ 不是逐像素独立的，且噪声 $n$ 在给定信号 $s$ 的条件下是逐像素独立的 [1]。'],
             'compound_plan_evidence': False,
             'selection_reason': 'prompt_contract_block',
             'strict_locate': True,
             'render_locale': 'zh',
             'card_display_contract_version': 2,
             'card_visible_sections': ['evidence', 'locator'],
             'card_view': {'version': 2,
                           'route': 'system_a',
                           'kind': 'answer_evidence',
                           'header': {'kicker': '答案依据',
                                      'title': 'noise2void.pdf',
                                      'subtitle': 'Learning Denoising from Single Noisy Images / 1 Introduction · p. 2 '
                                                  '· paragraph'},
                           'sections': [{'id': 'evidence',
                                         'label': '原文证据',
                                         'text': 'In this work we make two simple statistical assumptions: ( i ) the '
                                                 'signal s is not pixel-wise independent, ( ii ) the noise n is '
                                                 'conditionally pixel-wise independent given the signal s .',
                                         'kind': 'quote',
                                         'hint': '',
                                         'tone': ''},
                                        {'id': 'locator',
                                         'label': '原文位置',
                                         'text': 'Learning Denoising from Single Noisy Images / 1 Introduction · p. 2 '
                                                 '· paragraph',
                                         'kind': 'locator',
                                         'hint': '',
                                         'tone': ''}],
                           'summary': 'In this work we make two simple statistical assumptions: ( i ) the signal s is '
                                      'not pixel-wise independent, ( ii ) the noise n is conditionally pixel-wise '
                                      'independent given the signal s .',
                           'quality': {'label': '证据匹配',
                                       'score': 0.9,
                                       'flags': ['occurrence_specific_claim'],
                                       'warning': ''}},
             'metadata_export_acceptance': {'contract_version': 1,
                                            'quality_ok': False,
                                            'export_ready': False,
                                            'export_mode': '',
                                            'required_fields': ['source', 'title', 'authors', 'venue', 'year', 'doi'],
                                            'field_ready': {'source': True,
                                                            'title': True,
                                                            'authors': False,
                                                            'venue': False,
                                                            'year': False,
                                                            'doi': False},
                                            'missing_fields': ['authors', 'venue', 'year', 'doi'],
                                            'issue_codes': ['missing_authors',
                                                            'missing_venue',
                                                            'missing_year',
                                                            'missing_doi'],
                                            'score': 36,
                                            'doi': '',
                                            'summary': {'present': True,
                                                        'export_ready': True,
                                                        'status': 'grounded',
                                                        'score': 0,
                                                        'source': 'citation_plan_claim_window',
                                                        'provider': '',
                                                        'issues': []},
                                            'summary_export_ready': True,
                                            'summary_status': 'grounded'},
             'reader_evidence_quote': 'independently drawn noise n and n ′ . Naturally, a neural network cannot learn '
                                      'to perfectly predict one noisy image from another one. However, networks '
                                      'trained on this im- possible training task can produce results that converge to '
                                      'the same predictions as traditionally trained networks that do have access to '
                                      'ground truth images [10]. In cases where ground truth data is physically '
                                      'unobtainable, N2N can still enable the training of denoising networks. However, '
                                      'this requires that two images capturing the same content ( s ) with independent '
                                      'noises ( n , n ′ ) can be acquired [1]. Despite these advantages of N2N '
                                      'training, there are at least two shortcomings to this approach: ( i ) N2N '
                                      'training requires the availability of pairs of noisy images, and ( ii ) the '
                                      'acquisition of such pairs with (quasi) constant s is only possible for (quasi) '
                                      'static scenes. Here we present N OISE 2V OID (N2V), a novel training scheme '
                                      'that overcomes both limitations. Just as N2N, also N2V leverages on the '
                                      'observation that high quality denoising models can be trained without the '
                                      'availability of clean ground truth data. However, unlike N2N or traditional '
                                      'training, N2V can also be applied to data for which neither noisy image pairs '
                                      'nor clean target images are available. In this work we make two simple '
                                      'statistical assumptions: ( i ) the signal s is not pixel-wise independent, ( ii '
                                      ') the noise n is conditionally pixel-wise independent given the signal s . We '
                                      'evaluate the performance of N2V on the BSD68 dataset [15] and simulated '
                                      'microscopy data 1 . We then compare our results to the ones obtained by a '
                                      'traditionally trained network [22], a N2N trained network, and BM3D [16], a '
                                      'powerful but training-free baseline. While it cannot be expected that our '
                                      'approach outperforms methods that have additional information available during '
                                      'training, we observe that the denoising performance of our results only drops '
                                      'moderately and is still outperforming BM3D. Additionally, we apply N2V training '
                                      'and prediction to three biomedical datasets: cryo-TEM images from [1], and two '
                                      'datasets from the Cell Tracking Challenge 2 [18]. For all these examples, the '
                                      'traditional training scheme cannot be applied due to the lack of ground truth '
                                      'data and N2N training is only applicable on the cryo-TEM data. This '
                                      'demonstrates the tremendous practical utility of our method. In summary, our '
                                      'main contributions are: • Introduction of N OISE 2V OID , a novel approach for '
                                      'training denoising CNNs that requires only a body of single, noisy images. • '
                                      'Comparison of our N2V trained denoising results to results obtained with '
                                      'existing CNN training schemes [22,10] and a non - trained method [16].',
             'reader_evidence_source': 'verified_source_block',
             'citation_plan_evidence_selection_reason': 'prompt_contract_block',
             'source_excerpt_previous_source': 'citation_plan_claim_window',
             'answer_hit_num': 1,
             'original_num': 1,
             'answer_hit_linked_nums': [1],
             'display_num': 2},
            {'num': 1,
             'anchor': 'kb-cite-640b3f503a-2',
             'source_name': 'noise2self.pdf',
             'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\r48\\markdown\\noise2self\\noise2self.en.md',
             'raw': 'In this paper, we propose a framework for blind denoising based on self-supervision . We use '
                    'groups of features whose noise is independent conditional on the true signal to predict one '
                    'another. This allows us to learn denoising functions from single noisy measurements of each '
                    'object, with performance close to that of supervised methods.',
             'title': '1. Introduction',
             'authors': '',
             'venue': '',
             'year': '',
             'volume': '',
             'issue': '',
             'pages': '',
             'doi': '',
             'doi_url': '',
             'cite_fmt': '',
             'is_inpaper': False,
             'linked_nums': [1],
             'evidence_fingerprint': '734abd47fd805ce0ec52',
             'citation_route': 'system_a',
             'routing_reason': 'retrieval_hit',
             'routing_confidence': 0.9,
             'summary_line': 'In this paper, we propose a framework for blind denoising based on self-supervision . We '
                             'use groups of features whose noise is independent conditional on the true signal to '
                             'predict one another. This allows us to learn denoising functions from single noisy '
                             'measurements of each object, with performance close to that of supervised methods.',
             'summary_source': 'citation_plan_claim_window',
             'answer_claim': '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 。',
             'heading_path': '1. Introduction',
             'evidence_quote': 'In this paper, we propose a framework for blind denoising based on self-supervision . '
                               'We use groups of features whose noise is independent conditional on the true signal to '
                               'predict one another. This allows us to learn denoising functions from single noisy '
                               'measurements of each object, with performance close to that of supervised methods.',
             'evidence_source': 'verified_source_excerpt',
             'location_label': '1. Introduction · p. 1 · paragraph',
             'support_relation': '该引用复用生成回答时实际提供的原文证据，且与答案中的关键词一致。',
             'why_line': '',
             'block_id': 'blk_541194ce1299_00007',
             'anchor_id': 'p_00005',
             'anchor_kind': 'paragraph',
             'page_start': 1,
             'page_end': 1,
             'score': 20.784303947519103,
             'binding_status': 'grounded',
             'binding_confidence': 0.9,
             'binding_reason': '该引用复用生成回答时实际提供的原文证据，且与答案中的关键词一致。',
             'binding_overlap_terms': ['conditional', 'independent', 'noise', 'noisy', 'signal'],
             'card_kind': 'answer_evidence',
             'card_title': 'noise2self.pdf',
             'card_subtitle': '1. Introduction · p. 1 · paragraph',
             'card_takeaway_label': '证据重点',
             'card_takeaway': '',
             'card_claim_label': '答案要点',
             'card_claim': '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 。',
             'card_locator_label': '原文位置',
             'card_locator': '1. Introduction · p. 1 · paragraph',
             'card_evidence_label': '原文证据',
             'card_evidence': 'In this paper, we propose a framework for blind denoising based on self-supervision . '
                              'We use groups of features whose noise is independent conditional on the true signal to '
                              'predict one another. This allows us to learn denoising functions from single noisy '
                              'measurements of each object, with performance close to that of supervised methods.',
             'card_context_summary': '',
             'card_reference_label': '',
             'card_reference_entry': '',
             'card_support_label': '',
             'card_support_explanation': '',
             'card_quality_label': '证据匹配',
             'card_quality_score': 0.9,
             'card_quality_flags': ['occurrence_specific_claim'],
             'card_warning': '',
             'card_flow': [],
             'system_b_trace_complete': False,
             'system_b_trace_score': 0.0,
             'system_b_trace_reason': '',
             'system_b_trace_flags': [],
             'system_b_trace_steps': [],
             'system_b_trace_answer': '',
             'system_b_trace_context': '',
             'system_b_trace_reference': '',
             'system_b_trace_locator': '',
             'system_b_trace_source': '',
             'citation_budget_key': 'plan:2123b4c07b952377e0d7fbe127cc82898e240e6d',
             'occurrence_specific': True,
             'answer_claims': ['Noise2Self 的独立性要求 - Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性。 - '
                               '引言中的表述是：使用“噪声在给定真实信号下条件独立”的特征组来互相预测。',
                               '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立。',
                               'Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性。',
                               '引言中的表述是：使用“噪声在给定真实信号下条件独立”的特征组来互相预测。',
                               '因此它们并不声称能处理任意相关噪声。',
                               '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 。',
                               '** 两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 [2]。',
                               '- 引言中的表述是：使用“噪声在给定真实信号下条件独立”的特征组来互相预测 [2]。',
                               '因此它们并不声称能处理任意相关噪声 [2]。',
                               'Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性 。',
                               '- Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性 [2]。'],
             'evidence_pick_score': 8.45,
             'citation_plan_slot': True,
             'passage_bound_claims': ['两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 [2]。',
                                      '引言中的表述是：使用“噪声在给定真实信号下条件独立”的特征组来互相预测 [2]。',
                                      '因此它们并不声称能处理任意相关噪声 [2]。'],
             'compound_plan_evidence': False,
             'selection_reason': 'prompt_contract_block',
             'strict_locate': True,
             'render_locale': 'zh',
             'card_display_contract_version': 2,
             'card_visible_sections': ['evidence', 'locator'],
             'card_view': {'version': 2,
                           'route': 'system_a',
                           'kind': 'answer_evidence',
                           'header': {'kicker': '答案依据',
                                      'title': 'noise2self.pdf',
                                      'subtitle': '1. Introduction · p. 1 · paragraph'},
                           'sections': [{'id': 'evidence',
                                         'label': '原文证据',
                                         'text': 'In this paper, we propose a framework for blind denoising based on '
                                                 'self-supervision . We use groups of features whose noise is '
                                                 'independent conditional on the true signal to predict one another. '
                                                 'This allows us to learn denoising functions from single noisy '
                                                 'measurements of each object, with performance close to that of '
                                                 'supervised methods.',
                                         'kind': 'quote',
                                         'hint': '',
                                         'tone': ''},
                                        {'id': 'locator',
                                         'label': '原文位置',
                                         'text': '1. Introduction · p. 1 · paragraph',
                                         'kind': 'locator',
                                         'hint': '',
                                         'tone': ''}],
                           'summary': 'In this paper, we propose a framework for blind denoising based on '
                                      'self-supervision . We use groups of features whose noise is independent '
                                      'conditional on the true signal to predict one another. This allows us to learn '
                                      'denoising functions from single noisy measurements of each object, with '
                                      'performance close to that of supervised methods.',
                           'quality': {'label': '证据匹配',
                                       'score': 0.9,
                                       'flags': ['occurrence_specific_claim'],
                                       'warning': ''}},
             'metadata_export_acceptance': {'contract_version': 1,
                                            'quality_ok': False,
                                            'export_ready': False,
                                            'export_mode': '',
                                            'required_fields': ['source', 'title', 'authors', 'venue', 'year', 'doi'],
                                            'field_ready': {'source': True,
                                                            'title': True,
                                                            'authors': False,
                                                            'venue': False,
                                                            'year': False,
                                                            'doi': False},
                                            'missing_fields': ['authors', 'venue', 'year', 'doi'],
                                            'issue_codes': ['missing_authors',
                                                            'missing_venue',
                                                            'missing_year',
                                                            'missing_doi'],
                                            'score': 36,
                                            'doi': '',
                                            'summary': {'present': True,
                                                        'export_ready': True,
                                                        'status': 'grounded',
                                                        'score': 0,
                                                        'source': 'citation_plan_claim_window',
                                                        'provider': '',
                                                        'issues': []},
                                            'summary_export_ready': True,
                                            'summary_status': 'grounded'},
             'reader_evidence_quote': 'In this paper, we propose a framework for blind denoising based on '
                                      'self-supervision . We use groups of features whose noise is independent '
                                      'conditional on the true signal to predict one another. This allows us to learn '
                                      'denoising functions from single noisy measurements of each object, with '
                                      'performance close to that of supervised methods. The same approach can also be '
                                      'used to calibrate traditional image denoising methods such as median filters '
                                      'and non-local means,',
             'reader_evidence_source': 'verified_source_block',
             'citation_plan_evidence_selection_reason': 'prompt_contract_block',
             'source_excerpt_previous_source': 'citation_plan_claim_window',
             'answer_hit_num': 2,
             'original_num': 2,
             'answer_hit_linked_nums': [2],
             'display_num': 1},
            {'num': 1,
             'anchor': 'kb-cite-a901944009-2',
             'source_name': 'noise2self.pdf',
             'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\r48\\markdown\\noise2self\\noise2self.en.md',
             'raw': 'We propose a general framework for denoising high-dimensional measurements which requires no '
                    'prior on the signal, no estimate of the noise, and no clean training data. The only assumption is '
                    'that the noise exhibits statistical independence across different dimensions of the measurement, '
                    'while the true signal exhibits some correlation. For a broad class of functions (“ J '
                    '-invariant”), it is then possible to estimate the performance of a denoiser from noisy data '
                    'alone.',
             'title': 'Abstract',
             'authors': '',
             'venue': '',
             'year': '',
             'volume': '',
             'issue': '',
             'pages': '',
             'doi': '',
             'doi_url': '',
             'cite_fmt': '',
             'is_inpaper': False,
             'linked_nums': [1],
             'evidence_fingerprint': '7425ecf9f150e71b1dff',
             'citation_route': 'system_a',
             'routing_reason': 'retrieval_hit',
             'routing_confidence': 0.9,
             'summary_line': 'We propose a general framework for denoising high-dimensional measurements which '
                             'requires no prior on the signal, no estimate of the noise, and no clean training data. '
                             'The only assumption is that the noise exhibits statistical independence across different '
                             'dimensions of the measurement, while the true signal exhibits some correlation. For a '
                             'broad class of functions (“ J -invariant”), it is then possible to estimate the '
                             'performance of a denoiser from noisy data alone.',
             'summary_source': 'citation_plan_claim_window',
             'answer_claim': 'Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性 。',
             'heading_path': 'Abstract',
             'evidence_quote': 'We propose a general framework for denoising high-dimensional measurements which '
                               'requires no prior on the signal, no estimate of the noise, and no clean training data. '
                               'The only assumption is that the noise exhibits statistical independence across '
                               'different dimensions of the measurement, while the true signal exhibits some '
                               'correlation. For a broad class of functions (“ J -invariant”), it is then possible to '
                               'estimate the performance of a denoiser from noisy data alone.',
             'evidence_source': 'verified_source_excerpt',
             'location_label': 'Abstract · p. 1 · paragraph',
             'support_relation': '该引用复用生成回答时实际提供的原文证据，且与答案中的关键词一致。',
             'why_line': '',
             'block_id': 'blk_541194ce1299_00002',
             'anchor_id': 'p_00001',
             'anchor_kind': 'paragraph',
             'page_start': 1,
             'page_end': 1,
             'score': 20.784303947519103,
             'binding_status': 'grounded',
             'binding_confidence': 0.9,
             'binding_reason': '该引用复用生成回答时实际提供的原文证据，且与答案中的关键词一致。',
             'binding_overlap_terms': ['independence',
                                       'independent',
                                       'measurement',
                                       'measurements',
                                       'noise',
                                       'noisy',
                                       'signal',
                                       'true'],
             'card_kind': 'answer_evidence',
             'card_title': 'noise2self.pdf',
             'card_subtitle': 'Abstract · p. 1 · paragraph',
             'card_takeaway_label': '证据重点',
             'card_takeaway': 'Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性。',
             'card_claim_label': '答案要点',
             'card_claim': 'Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性 。',
             'card_locator_label': '原文位置',
             'card_locator': 'Abstract · p. 1 · paragraph',
             'card_evidence_label': '原文证据',
             'card_evidence': 'We propose a general framework for denoising high-dimensional measurements which '
                              'requires no prior on the signal, no estimate of the noise, and no clean training data. '
                              'The only assumption is that the noise exhibits statistical independence across '
                              'different dimensions of the measurement, while the true signal exhibits some '
                              'correlation. For a broad class of functions (“ J -invariant”), it is then possible to '
                              'estimate the performance of a denoiser from noisy data alone.',
             'card_context_summary': '',
             'card_reference_label': '',
             'card_reference_entry': '',
             'card_support_label': '',
             'card_support_explanation': '',
             'card_quality_label': '证据匹配',
             'card_quality_score': 0.9,
             'card_quality_flags': ['occurrence_specific_claim'],
             'card_warning': '',
             'card_flow': [],
             'system_b_trace_complete': False,
             'system_b_trace_score': 0.0,
             'system_b_trace_reason': '',
             'system_b_trace_flags': [],
             'system_b_trace_steps': [],
             'system_b_trace_answer': '',
             'system_b_trace_context': '',
             'system_b_trace_reference': '',
             'system_b_trace_locator': '',
             'system_b_trace_source': '',
             'citation_budget_key': 'plan:dd19ac723c52a6a1ce118d291db73c21cf603bec',
             'occurrence_specific': True,
             'answer_claims': ['Noise2Self 的独立性要求 - Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性。 - '
                               '引言中的表述是：使用“噪声在给定真实信号下条件独立”的特征组来互相预测。',
                               '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立。',
                               'Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性。',
                               '引言中的表述是：使用“噪声在给定真实信号下条件独立”的特征组来互相预测。',
                               '因此它们并不声称能处理任意相关噪声。',
                               '两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 。',
                               '** 两篇论文都明确把“噪声在给定信号下跨像素/维度条件独立”作为核心前提，而不是对任意相关噪声都成立 [2]。',
                               '- 引言中的表述是：使用“噪声在给定真实信号下条件独立”的特征组来互相预测 [2]。',
                               '因此它们并不声称能处理任意相关噪声 [2]。',
                               'Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性 。',
                               '- Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性 [2]。'],
             'evidence_pick_score': 8.45,
             'citation_plan_slot': True,
             'passage_bound_claims': ['Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性 [2]。'],
             'compound_plan_evidence': False,
             'selection_reason': 'claim_source_passage',
             'strict_locate': True,
             'render_locale': 'zh',
             'card_display_contract_version': 2,
             'card_visible_sections': ['takeaway', 'evidence', 'locator'],
             'card_view': {'version': 2,
                           'route': 'system_a',
                           'kind': 'answer_evidence',
                           'header': {'kicker': '答案依据',
                                      'title': 'noise2self.pdf',
                                      'subtitle': 'Abstract · p. 1 · paragraph'},
                           'sections': [{'id': 'takeaway',
                                         'label': '证据重点',
                                         'text': 'Noise2Self 的摘要称其唯一假设是：噪声在不同测量维度间表现出统计独立，而真实信号表现出一定相关性。',
                                         'kind': 'insight',
                                         'hint': '',
                                         'tone': 'primary'},
                                        {'id': 'evidence',
                                         'label': '原文证据',
                                         'text': 'We propose a general framework for denoising high-dimensional '
                                                 'measurements which requires no prior on the signal, no estimate of '
                                                 'the noise, and no clean training data. The only assumption is that '
                                                 'the noise exhibits statistical independence across different '
                                                 'dimensions of the measurement, while the true signal exhibits some '
                                                 'correlation. For a broad class of functions (“ J -invariant”), it is '
                                                 'then possible to estimate the performance of a denoiser from noisy '
                                                 'data alone.',
                                         'kind': 'quote',
                                         'hint': '',
                                         'tone': ''},
                                        {'id': 'locator',
                                         'label': '原文位置',
                                         'text': 'Abstract · p. 1 · paragraph',
                                         'kind': 'locator',
                                         'hint': '',
                                         'tone': ''}],
                           'summary': 'We propose a general framework for denoising high-dimensional measurements '
                                      'which requires no prior on the signal, no estimate of the noise, and no clean '
                                      'training data. The only assumption is that the noise exhibits statistical '
                                      'independence across different dimensions of the measurement, while the true '
                                      'signal exhibits some correlation. For a broad class of functions (“ J '
                                      '-invariant”), it is then possible to estimate the performance of a denoiser '
                                      'from noisy data alone.',
                           'quality': {'label': '证据匹配',
                                       'score': 0.9,
                                       'flags': ['occurrence_specific_claim'],
                                       'warning': ''}},
             'metadata_export_acceptance': {'contract_version': 1,
                                            'quality_ok': True,
                                            'export_ready': True,
                                            'export_mode': 'system_a_local_source',
                                            'required_fields': ['source', 'title', 'authors', 'venue', 'year', 'doi'],
                                            'field_ready': {'source': True,
                                                            'title': True,
                                                            'authors': False,
                                                            'venue': False,
                                                            'year': False,
                                                            'doi': False},
                                            'missing_fields': ['authors', 'venue', 'year', 'doi'],
                                            'issue_codes': ['missing_authors',
                                                            'missing_venue',
                                                            'missing_year',
                                                            'missing_doi'],
                                            'score': 36,
                                            'doi': '',
                                            'summary': {'present': True,
                                                        'export_ready': True,
                                                        'status': 'grounded',
                                                        'score': 0,
                                                        'source': 'citation_plan_claim_window',
                                                        'provider': '',
                                                        'issues': []},
                                            'summary_export_ready': True,
                                            'summary_status': 'grounded'},
             'reader_evidence_quote': 'We propose a general framework for denoising high-dimensional measurements '
                                      'which requires no prior on the signal, no estimate of the noise, and no clean '
                                      'training data. The only assumption is that the noise exhibits statistical '
                                      'independence across different dimensions of the measurement, while the true '
                                      'signal exhibits some correlation. For a broad class of functions (“ J '
                                      '-invariant”), it is then possible to estimate the performance of a denoiser '
                                      'from noisy data alone. This allows us to calibrate J -invariant versions of any '
                                      'pa- rameterised denoising algorithm, from the single hyperparameter of a median '
                                      'filter to the millions of weights of a deep neural network. We demonstrate this '
                                      'on natural image and microscopy data, where we exploit noise independence '
                                      'between pixels, and on single-cell gene expression data, where we exploit '
                                      'independence between detections of individual molecules. This framework '
                                      'generalizes recent work on training neural nets from noisy images and on '
                                      'cross-validation for matrix factorization. arXiv:1901.11365v2 [cs.CV] 8 Jun '
                                      '2019',
             'reader_evidence_source': 'verified_source_block',
             'source_excerpt_previous_source': 'citation_plan_claim_window',
             'answer_hit_num': 2,
             'original_num': 2,
             'answer_hit_linked_nums': [2],
             'display_num': 1}]}]

EQUATION = {'doc_id': '81086e790000',
 'block_id': 'blk_81086e790000_00043',
 'anchor_id': 'eq_00004',
 'kind': 'equation',
 'heading_path': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                 'Noisier2Noise',
 'order_index': 43,
 'line_start': 97,
 'line_end': 99,
 'text': '$$ In other words, we have that E [ X | Z ] = 2 E [ Y | Z ] - Z . $$',
 'raw_text': '$$\nIn other words, we have that E [ X | Z ] = 2 E [ Y | Z ] - Z .\n$$',
 'page_start': 3,
 'page_end': 3,
 'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\independent-source26\\markdown\\noisier2noise\\noisier2noise.en.md'}

EQUATION55 = {'text': 'Given such a set of image pairs, the NN $\\mathcal{F}_{\\boldsymbol{\\theta}}(\\cdot)$, is trained '
         'by minimizing the following loss function:\n'
         '$$\n'
         '\\min_{\\boldsymbol{\\theta}} \\sum_{m=1}^M '
         '\\|\\mathcal{F}_{\\boldsymbol{\\theta}}(\\widehat{\\boldsymbol{y}}_m) - '
         '\\overline{\\boldsymbol{y}}_m\\|_{\\boldsymbol{b}_m}^2, \\tag{7}\n'
         '$$',
 'block_id': 'blk_dbf87c44cfd0_00055',
 'anchor_id': 'eq_00008',
 'page_start': 4,
 'page_end': 4,
 'heading_path': 'Self2Self With Dropout: Learning Self-Supervised Denoising From Single Image / 3. Main '
                 'Body / 3.2. Training Scheme',
 'source_path': 'F:\\research-papers\\2026\\Jan\\else\\kb_chat\\.tmp\\independent-source26\\markdown\\self2self\\self2self.en.md'}

MEAN36 = {'doc_id': '81086e790000',
 'block_id': 'blk_81086e790000_00036',
 'anchor_id': 'p_00027',
 'kind': 'paragraph',
 'heading_path': 'Noisier2Noise: Learning to Denoise from Unpaired Noisy Data / 3. Method / 3.2. '
                 'Noisier2Noise',
 'order_index': 36,
 'line_start': 77,
 'line_end': 77,
 'text': 'would be to simply subtract M from the input, Z , this is not possible. The best achievable '
         'strategy is instead to predict E [ Y | Z ] . We now argue that it is possible to extract an '
         'estimate of the clean image, E [ X | Z ] , from an estimate of E [ Y | Z ] . We first note that',
 'raw_text': 'would be to simply subtract M from the input, Z , this is not possible. The best achievable '
             'strategy is instead to predict E [ Y | Z ] . We now argue that it is possible to extract an '
             'estimate of the clean image, E [ X | Z ] , from an estimate of E [ Y | Z ] . We first note '
             'that',
 'page_start': 3,
 'page_end': 3}
