import torch
import torch.nn.functional as F

def balanced_mean(values, operations):
    return torch.stack([values[operations == op].mean() for op in operations.unique()]).mean()

def relative_vector_loss(pred, target):
    pred, target = pred.float().flatten(1), target.float().flatten(1)
    energy = target.square().mean(1)
    denominator = energy.clamp_min(0.0025)
    strength = energy / denominator
    mse = (pred - target).square().mean(1) / denominator
    cosine = F.cosine_similarity(pred, target, dim=1, eps=1e-4)
    norm = ((pred.norm(dim=1) - target.norm(dim=1)).square() / pred.shape[1]) / denominator
    return mse + 0.2 * (1 - cosine) * strength + 0.1 * norm

def editor_loss(output, target, operations, axes, amounts, pairs):
    pred = output['delta_z'].float()
    latent = balanced_mean(relative_vector_loss(pred, target), operations)
    if pairs.numel():
        a, b = pairs[:, 0], pairs[:, 1]
        pair = relative_vector_loss(pred[a] - pred[b], target[a] - target[b]).mean()
    else:
        pair = pred.sum() * 0
    command = F.cross_entropy(output['operation_logits'].float(), operations)
    axis_mask = axes >= 0
    if axis_mask.any():
        command = command + F.cross_entropy(output['axis_logits'][axis_mask].float(), axes[axis_mask])
    amount_mask = operations != 3
    if amount_mask.any():
        command = command + F.smooth_l1_loss(output['amount'][amount_mask].float(), amounts[amount_mask])
    return latent + 0.5 * pair + 0.05 * command, {'latent': latent, 'pair': pair, 'command': command}

def geometry_loss(model, predicted, target, surface_target, surface_other, empty, reference):
    queries = torch.cat([surface_target, surface_other, empty, reference], dim=0).unsqueeze(0)
    counts = [len(p) for p in [surface_target, surface_other, empty, reference]]
    with torch.no_grad():
        soft_reference = model.query_geometry(reference.unsqueeze(0), latents=model.decode(target))[0].float()
        scale = soft_reference.square().mean().sqrt().clamp_min(1.0)
    outputs = model.query_geometry(queries, latents=model.decode(predicted))[0].float().split(counts)
    surfaces = [F.smooth_l1_loss(p / scale, torch.zeros_like(p)) for p in outputs[:2] if p.numel()]
    surface = torch.stack(surfaces).mean()
    free = F.softplus(outputs[2]).mean() if outputs[2].numel() else surface * 0
    soft = F.smooth_l1_loss(outputs[3] / scale, soft_reference / scale)
    return surface + 0.5 * free + 0.1 * soft


def functional_loss(student, teacher, reference, weight):
    """Distill signed field responses, including near-surface occupancy and empty-space margins."""
    def average(x, w):
        return (x * w).sum(1) / w.sum(1).clamp_min(1.)

    # Teacher and student query identical points. Logits keep gradients for deeply missed surfaces.
    scale = (teacher - reference).abs().clamp(2., 8.).sqrt()
    signed = F.smooth_l1_loss(student / scale, teacher / scale, reduction='none', beta=.5)
    occ = (student.sigmoid() - teacher.sigmoid()).square()
    response = signed + 2. * occ
    core, grid, shell, vacant, keep = response.split((64, 32, 96, 64, 384), dim=1)
    wc, wg, ws, wv, wk = weight.split((64, 32, 96, 64, 384), dim=1)
    # Strong supervision at missing target sites that the teacher actually brings towards zero.
    gain = ((teacher[:, :96] - reference[:, :96]) / 4.).clamp(0., 1.)
    target = average(core * (1. + gain[:, :64]), wc)
    target = target + .6 * average(grid * (1. + gain[:, 64:]), wg)
    # Outside and vacated points must not grow matter past the teacher's negative margin.
    outward = F.relu(student[:, 96:256] - teacher[:, 96:256].clamp(-1., 0.))
    empty = ws * (reference[:, 96:192] < 0) * (teacher[:, 96:192] < 0)
    excess = average(shell, ws) + average(outward[:, :96], empty)
    old = average(vacant + outward[:, 96:] * (teacher[:, 192:256] < 0), wv)
    # Preserve the frozen starting surface too, so that teacher leakage need not be copied.
    drift = (student[:, 256:].sigmoid() - reference[:, 256:].sigmoid()).abs()
    protect = average(keep, wk) + 2. * average(drift, wk)
    total = target + 1.35 * excess + 1.1 * old + 2. * protect
    return torch.stack([total, target, excess, old, protect], dim=1)


def protected_functional_loss(student, teacher, reference, weight):
    """Penalize drift from the pre-correction shape and new matter in protected cavities."""
    result = functional_loss(student, teacher, reference, weight)
    delta = student.sigmoid() - reference.sigmoid()
    keep = weight[:, 256:]
    outside = (delta[:, 256:].abs() * keep).sum(1) / keep.sum(1).clamp_min(1.)
    shell = weight[:, 96:192] * (teacher[:, 96:192] < 0.) * (reference[:, 96:192] < 0.)
    growth = (delta[:, 96:192].relu() * shell).sum(1) / shell.sum(1).clamp_min(1.)
    total = result[:, 0] + 12. * outside + 4. * growth
    return torch.cat([total[:, None], result[:, 1:], outside[:, None], growth[:, None]], dim=1)


def response_surface(field, interpolation, weight):
    """Require a zero crossing near the GT point inside its native extraction cell."""
    cells = field[:, 640:].reshape(len(field), 32, 8)
    center = (cells * interpolation).sum(-1)
    miss = F.softplus(.25 - cells.amax(-1)) + F.softplus(.25 + cells.amin(-1))
    error = miss + .5 * F.smooth_l1_loss(center, torch.zeros_like(center), reduction='none')
    valid = weight[:, :32]
    return (error * valid).sum(1) / valid.sum(1).clamp_min(1.)


def response_loss(field, teacher, reference, weight, interpolation, config):
    """Supervise actual surface support while restricting exterior growth and other-region drift."""
    main = field[:, :640]
    base = functional_loss(main, teacher, reference, weight)
    support = response_surface(field, interpolation, weight)
    change = main.sigmoid() - reference.sigmoid()
    keep = weight[:, 256:]
    drift = (change[:, 256:].abs() * keep).sum(1) / keep.sum(1).clamp_min(1.)
    shell = weight[:, 96:192] * (teacher[:, 96:192] < 0.) * (reference[:, 96:192] < 0.)
    growth = (change[:, 96:192].relu() * shell).sum(1) / shell.sum(1).clamp_min(1.)
    total = base[:, 0] + config['support_weight'] * support
    total = total + config['protect_weight'] * drift + config['growth_weight'] * growth
    return torch.cat([total[:, None], base, support[:, None], drift[:, None], growth[:, None]], dim=1)


def reliable_loss(student,teacher,original,reference,weight):
    """Compare opposite commands, using absence versus persistence for deletion."""
    def mean(x,w):
        return (x*w).sum(1)/w.sum(1).clamp_min(1.)
    removed = weight[:,:64].sum(1)==0
    vacant = weight[:,192:256]
    exterior = weight[:,96:192]*(original[:,96:192]<0.)
    keep = weight[:,256:640]
    def responses(field):
        stencil = field[:,640:].reshape(len(field),2,64,7)
        # Low penalty when the zero level set intersects a sampled neighbourhood.
        penalty = F.softplus(-stencil.amax(-1))+F.softplus(stencil.amin(-1))
        cost = torch.asinh(penalty/2.)
        foreground = cost[:,0].mean(1)
        preference = cost[:,1]-cost[:,0]
        empty = F.softplus(field[:,192:256]+1.)
        removal = mean(torch.asinh(empty/2.),vacant)
        return torch.where(removed,removal,foreground),torch.where(removed[:,None],-torch.asinh(empty/2.),preference)
    orig,zero = responses(original)
    taught,goal = responses(teacher)
    surface,pred = responses(student)
    valid = torch.where(removed[:,None],vacant,torch.ones_like(vacant))
    desired = goal-zero
    actual = pred-zero
    benefit = mean(desired,valid)
    trust = benefit.relu()/(benefit.relu()+.08)
    trust = trust*((orig-taught+.02)/.1).clamp(0.,1.)
    # A reversed direction or a missing target cannot supervise the teacher term.
    match = mean(F.smooth_l1_loss(actual,desired,reduction='none'),valid)
    angle = F.cosine_similarity(actual*valid,desired*valid,dim=1,eps=1.e-5)
    anchor = functional_loss(student[:,:640],teacher[:,:640],reference,weight)[:,0]
    kd = trust*(match+.5*(1.-angle)+.25*anchor)
    # The counterexample is a geometric probe, never a fabricated target latent.
    # The cap stops the optimizer from pushing unrelated surfaces arbitrarily far.
    ranking = mean(.12*F.softplus((.08-actual)/.12),valid)
    other = (student[:,256:640].sigmoid()-original[:,256:640].sigmoid()).abs()
    protect = mean(other,keep)
    src = weight[:,256:448]
    rebuild = mean(torch.asinh(student[:,256:448].abs()/3.),src)
    growth = mean((student[:,96:192].sigmoid()-original[:,96:192].sigmoid()).relu(),exterior)
    old = mean(torch.asinh(F.softplus(student[:,192:256]+1.)/2.),vacant)
    total = kd+2.*ranking+surface+.45*old+12.*protect+.35*rebuild+3.*growth
    return torch.stack([total,mean(actual,valid),benefit,trust,protect,surface,rebuild,old,growth],dim=1)


def change_loss(student,teacher,original,reference,weight):
    """Distill source-relative responses and the change between paired old/new locations."""
    def mean(x,w):
        return (x*w).sum(1)/w.sum(1).clamp_min(1.)
    def response(x):
        return torch.asinh((x-original)/3.)
    pred = response(student)
    goal = response(teacher)
    # Core, the matching pre-edit sites and valid vacated points only.
    def local(x):
        return torch.cat([x[:,:64],x[:,640:],x[:,192:256]*weight[:,192:256]],dim=1)
    def match(a,b):
        cosine = F.cosine_similarity(a,b,dim=1,eps=1.e-5)
        energy = b.square().mean(1)
        reliable = energy/(energy+.01)
        length = torch.log(a.square().mean(1)+.01)-torch.log(energy+.01)
        cost = reliable*(1.-cosine)+.12*F.smooth_l1_loss(length,torch.zeros_like(length),reduction='none')
        return cost,cosine
    direction,cos = match(local(pred),local(goal))
    contrast,pair_cos = match(pred[:,:64]-pred[:,640:],goal[:,:64]-goal[:,640:])
    # Constrain changes relative to the actual input, separately from upstream drift.
    keep = weight[:,256:640]
    protect = mean((student[:,256:640].sigmoid()-original[:,256:640].sigmoid()).abs(),keep)
    empty = weight[:,192:256]
    old = mean(F.relu(student[:,192:256]+1.),empty)
    shell = weight[:,96:192]*(teacher[:,96:192]<0.)*(original[:,96:192]<0.)
    excess = mean((student[:,96:192].sigmoid()-original[:,96:192].sigmoid()).relu(),shell)
    anchor = functional_loss(student[:,:640],teacher[:,:640],reference,weight)[:,0]
    loss = direction+1.5*contrast+.35*anchor+8.*protect+.35*old+3.*excess
    return torch.stack([loss,cos,pair_cos,protect,old,excess,anchor],dim=1)


def response_alignment(change, direction):
    """Smooth the cosine at the exactly zero warm start."""
    flat = change.flatten(1)
    length = (flat.square().sum(1) + .05 ** 2).sqrt()
    return (flat * direction.flatten(1)).sum(1) / length


def trajectory_loss(predicted, target):
    """Match the direction of each accepted teacher step and discourage spurious motion."""
    origin = torch.zeros_like(predicted[:, :1])
    movement = torch.diff(predicted, dim=1, prepend=origin).flatten(2)
    desired = torch.diff(target, dim=1, prepend=origin).flatten(2)
    length = desired.norm(dim=2)
    angle = 1. - F.cosine_similarity(movement, desired, dim=2, eps=1.e-6)
    # Late steps may legitimately stay at the last accepted teacher iterate.
    distance = (movement - desired).square().sum(2) / length.square().clamp_min(3.)
    return ((length > .1) * angle + .15 * distance).mean()


def localization_kl(student, teacher, temperature=10.):
    """LD (Zheng et al., CVPR 2022). Match the authors' mean over location bins."""
    target = F.softmax(teacher.detach() / temperature, dim=-1)
    log_prob = F.log_softmax(student / temperature, dim=-1)
    return F.kl_div(log_prob, target, reduction='none').mean(-1) * temperature ** 2


def cell_logits(corners, edges):
    """Twelve possible crossing edges plus a bin for no crossing in the cell."""
    a = corners.index_select(-1, edges[0])
    b = corners.index_select(-1, edges[1])
    opposite = torch.logaddexp(a, b) - F.softplus(a) - F.softplus(b)
    inside = F.logsigmoid(corners).sum(-1, keepdim=True)
    outside = F.logsigmoid(-corners).sum(-1, keepdim=True)
    return torch.cat([opposite, torch.logaddexp(inside, outside)], dim=-1)


def surface_loss(field, teacher, reference, weight, labels, edges, config):
    """Distill crossing locations. GT surface support remains useful when both models miss."""
    base = functional_loss(field[:, :640], teacher, reference, weight)
    cells = field[:, 640:].reshape(len(field), -1, 8)
    loss = localization_kl(cell_logits(cells, edges), labels, config['temperature'])
    def average(value, mask):
        return (value * mask).sum(1) / mask.sum(1).clamp_min(1.)
    target_mask = weight[:, :32]
    other_mask = weight[:, 256:320]
    target = average(loss[:, :32], target_mask)
    other = average(loss[:, 32:], other_mask)
    # Encourage opposite signs on GT cells, never on a removed part or exterior shell.
    part = cells[:, :32]
    bracket = F.softplus(.25 - part.amax(-1)) + F.softplus(.25 + part.amin(-1))
    support = average(bracket, target_mask)
    total = base[:, 0] + config['target_kd'] * target + config['other_kd'] * other
    total = total + config['support_weight'] * support
    return torch.cat([total[:, None], base[:, 1:], target[:, None], other[:, None], support[:, None]], dim=1)

