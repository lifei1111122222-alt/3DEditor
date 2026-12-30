import argparse
import sys
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

def main():
    parser = argparse.ArgumentParser(description='LatentFieldEditor | Four-operation editing and locality distillation')
    parser.add_argument('--mode', required=True, choices=['check', 'prepare', 'train', 'preview', 'infer',
                                                        'distill', 'student_eval', 'student_infer',
                                                        'focus_prepare', 'focus_train', 'focus_select', 'mesh_test',
                                                        'normal_prepare', 'normal_distill', 'normal_mesh', 'oracle_mesh',
                                                        'dense_prepare', 'dense_distill', 'dense_mesh',
                                                        'functional_distill', 'functional_mesh',
                                                        'gated_distill', 'gated_mesh',
                                                        'surface_distill', 'surface_mesh',
                                                        'trajectory_distill', 'trajectory_mesh', 'oracle_localization',
                                                        'oracle_chain', 'response_distill', 'direction_reachability',
                                                        'projected_oracle', 'separated_distill', 'compact_distill',
                                                        'compact_ablation', 'confidence_train', 'calibrated_train',
                                                        'sparse_train', 'sparse_localization', 'spatial_train',
                                                        'spatial_localization', 'region_distill', 'region_localization',
                                                        'region_holdout', 'correspondence_distill', 'correspondence_probe',
                                                        'correspondence_holdout', 'transport_distill',
                                                        'affinity_train', 'affinity_localization', 'affinity_probe', 'affinity_infer',
                                                        'verifier_distill', 'ceiling_eval', 'adaptive_eval',
                                                        'change_distill','change_eval','reliable_distill','reliable_eval',
                                                        'detail_distill','detail_eval','support_distill','support_eval',
                                                        'boundary_eval','cohesion_distill','cohesion_eval',
                                                        'proposal_distill','proposal_eval','pivot_distill','pivot_eval',
                                                        'assembly_distill','assembly_eval','fieldcut_eval',
                                                        'semantic_distill','semantic_eval','facet_distill','facet_eval',
                                                        'continuous_eval','subdivision_eval','contact_eval','contact_connectivity',
                                                        'mesh_conflict','mesh_repair','mesh_elastic','joint_acceptance','blendedpc_eval',
                                                        'changeit3d_eval','surface_factorial','literature_eval','perception',
                                                        'joint_distill','joint_eval','contrast_distill','contrast_eval',
                                                        'set_distill','set_eval','align_distill','align_eval',
                                                        'point_distill','point_eval','view_eval','view_oracle',
                                                        'projection_train','projection_eval','projection_accept',
                                                        'projection_group','projection_test',
                                                        'island_distill','island_eval','island_complete',
                                                        'completion_mesh','completion_test','scale_distill','scale_eval',
                                                        'match_distill','match_eval','match_gate','appearance_prepare',
                                                        'appearance_distill','appearance_eval','appearance_ranks',
                                                        'hierarchy_distill','hierarchy_eval','true_mask_eval','find3d_eval',
                                                        'prototype_eval','decision_train','decision_eval',
                                                        'ranking_distill','ranking_eval','candidate_terms','candidate_structure','source_paired',
                                                        'source_backbone','partllm_predict','partllm_eval','find3d_supervised','find3d_prior',
                                                        'encoder_consistency',
                                                        'expert_distill','expert_eval',
                                                        'generalization_test','tiny_group_test','island_ablation','comparison_eval',
                                                        'stability_train','stability_eval','factorial_train','factorial_eval',
                                                        'transfer_eval','motion_train','motion_eval',
                                                        'evidence_train','evidence_eval','retrieval_eval','patchalign_eval',
                                                        'patchhead_train','patchhead_eval','efficiency_eval','language_eval',
                                                        'structured_eval','constrained_eval','exclusion_eval',
                                                        'scale_transfer_eval','compat_eval','compat_ablation','compat_holdout','compat_language',
                                                        'compat_referent','instruction_holdout','dual_holdout',
                                                        'localization_attribution','triangle_distill','triangle_eval'])
    parser.add_argument('--compat-root',type=Path,default=Path(r'E:\datasets\3DCoMPaT'))
    parser.add_argument('--student-method', '--student-version', choices=['jvp', 'focus', 'guarded', 'normal', 'control', 'dense',
                                                    'functional', 'gated', 'surface', 'trajectory', 'response', 'separated',
                                                    'compact', 'connected', 'trusted', 'calibrated','spatial',
                                                    'selective', 'region', 'supported', 'correspondence', 'grid',
                                                    'split', 'transport', 'clearance', 'verifier', 'anchored', 'adaptive',
                                                    'change','reliable','detail','protected','cohesion','proposal','pivot',
                                                    'assembly','fieldcut','semantic','facets','continuous','subdivision',
                                                    'contact','joint','contrast','set','align','point'], default='jvp')
    parser.add_argument('--data-root', type=Path, default=Path(r'F:\LatentFieldEditor'))
    parser.add_argument('--efficiency-arm',choices=['teacher','student','patch_prior','pipeline','random_gt'],
                        help=argparse.SUPPRESS)
    parser.add_argument('--partnet-root', type=Path, default=None)
    parser.add_argument('--shape-checkpoint', type=Path, default=None)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--stop-after-epoch', type=int, default=None)
    parser.add_argument('--batch-groups', type=int, default=8)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--review-action',choices=['prepare','serve','status','report'],default='status')
    parser.add_argument('--review-port',type=int,default=8786)
    parser.add_argument('--geometry-every', type=int, default=4)
    parser.add_argument('--geometry-start-epoch', type=int, default=2)
    parser.add_argument('--geometry-weight', type=float, default=0.25)
    parser.add_argument('--preview-models', type=int, default=2)
    parser.add_argument('--preview-checkpoint', choices=['best', 'last'], default='best')
    parser.add_argument('--depth', type=int, choices=[6, 7, 8], default=7)
    parser.add_argument('--latent', type=Path, default=None)
    parser.add_argument('--points', type=Path, default=None, help='Student inference: normalized 8192 x 3 source surface (.npy)')
    parser.add_argument('--source-mesh',type=Path,default=None,help='Optional unlabelled mesh in the point coordinate frame for reliable inference')
    parser.add_argument('--refine-boundary',action='store_true',help='Regularize unanchored faces in protected edits')
    parser.add_argument('--text', default=None)
    parser.add_argument('--clip-path', type=Path, default=None)
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--decode-limit', type=float, default=1.5)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_groups < 1 or args.workers < 0 or args.geometry_every < 0 or args.preview_models < 1:
        parser.error('Invalid training or preview configuration')
    print('Entry:', Path(__file__).resolve(), '| Mode:', args.mode, flush=True)
    from src import train as workflow
    getattr(workflow, args.mode)(args.data_root.resolve(), args)

if __name__ == '__main__':
    main()
