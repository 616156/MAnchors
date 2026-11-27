"""Base anchor functions"""
from __future__ import print_function
import numpy as np
import operator
import copy
import sklearn
import collections
from . import anchor_pruning


def matrix_subset(matrix, n_samples):
    if matrix.shape[0] == 0:
        return matrix
    n_samples = min(matrix.shape[0], n_samples)
    return matrix[np.random.choice(matrix.shape[0], n_samples, replace=False)]


class AnchorBaseBeam(object):
    def __init__(self):
        pass

    @staticmethod
    def kl_bernoulli(p, q):
        p = min(0.9999999999999999, max(0.0000001, p))
        q = min(0.9999999999999999, max(0.0000001, q))
        return (p * np.log(float(p) / q) + (1 - p) *
                np.log(float(1 - p) / (1 - q)))

    @staticmethod
    def dup_bernoulli(p, level):
        lm = p
        um = min(min(1, p + np.sqrt(level / 2.)), 1)
        qm = (um + lm) / 2.
#         print 'lm', lm, 'qm', qm, kl_bernoulli(p, qm)
        if AnchorBaseBeam.kl_bernoulli(p, qm) > level:
            um = qm
        else:
            lm = qm
        return um

    @staticmethod
    def dlow_bernoulli(p, level):
        um = p
        lm = max(min(1, p - np.sqrt(level / 2.)), 0)
        qm = (um + lm) / 2.
#         print 'lm', lm, 'qm', qm, kl_bernoulli(p, qm)
        if AnchorBaseBeam.kl_bernoulli(p, qm) > level:
            lm = qm
        else:
            um = qm
        return lm

    @staticmethod
    def compute_beta(n_features, t, delta):
        alpha = 1.1
        k = 405.5
        temp = np.log(k * n_features * (t ** alpha) / delta)
        return temp + np.log(temp)

    @staticmethod
    def lucb(sample_fns, initial_stats, epsilon, delta, batch_size, top_n,
             verbose=False, verbose_every=1):
        # initial_stats must have n_samples, positive
        n_features = len(sample_fns)
        n_samples = np.array(initial_stats['n_samples'])
        positives = np.array(initial_stats['positives'])
        ub = np.zeros(n_samples.shape)
        lb = np.zeros(n_samples.shape)
        for f in np.where(n_samples == 0)[0]:
            n_samples[f] += 1
            positives[f] += sample_fns[f](1)
        if n_features == top_n:
            return range(n_features)
        means = positives / n_samples
        t = 1

        def update_bounds(t):
            sorted_means = np.argsort(means)
            beta = AnchorBaseBeam.compute_beta(n_features, t, delta)
            J = sorted_means[-top_n:]
            not_J = sorted_means[:-top_n]
            for f in not_J:
                ub[f] = AnchorBaseBeam.dup_bernoulli(means[f], beta /
                                                     n_samples[f])
            for f in J:
                lb[f] = AnchorBaseBeam.dlow_bernoulli(means[f],
                                                      beta / n_samples[f])
            ut = not_J[np.argmax(ub[not_J])]
            lt = J[np.argmin(lb[J])]
            return ut, lt
        ut, lt = update_bounds(t)
        B = ub[ut] - lb[lt]
        verbose_count = 0
        while B > epsilon:
            verbose_count += 1
            if verbose and verbose_count % verbose_every == 0:
                print('Best: %d (mean:%.10f, n: %d, lb:%.4f)' %
                      (lt, means[lt], n_samples[lt], lb[lt]), end=' ')
                print('Worst: %d (mean:%.4f, n: %d, ub:%.4f)' %
                      (ut, means[ut], n_samples[ut], ub[ut]), end=' ')
                print('B = %.2f' % B)
            n_samples[ut] += batch_size
            positives[ut] += sample_fns[ut](batch_size)
            means[ut] = positives[ut] / n_samples[ut]
            n_samples[lt] += batch_size
            positives[lt] += sample_fns[lt](batch_size)
            means[lt] = positives[lt] / n_samples[lt]
            t += 1
            ut, lt = update_bounds(t)
            B = ub[ut] - lb[lt]
        sorted_means = np.argsort(means)
        return sorted_means[-top_n:]

    @staticmethod
    def ReduceBestTuples(sample_fn, previous_best, state, current_size, delta = -1e-1, batch_size = 10, mapping = {}, mapping1 = {}):
        normalize_tuple = lambda x: tuple(sorted(set(x)))  # noqa
        all_features = range(state['n_features'])
        coverage_data = state['coverage_data']
        current_idx = state['current_idx']
        data = state['data'][:current_idx]
        labels = state['labels'][:current_idx]
        if len(previous_best) == 0:
            return previous_best, current_size

        # tuples = []
        # for t in previous_best:
        #     tmp_t = ()
        #     las_t = ()
        #     for x in t:
        #         las_t = copy.deepcopy(tmp_t)
        #         tmp_t = normalize_tuple(tmp_t + (x, ))
        #         if(len(tmp_t) > 1):
        #             state['t_order'][tmp_t] = copy.deepcopy(state['t_order'][las_t])
        #             state['t_order'][tmp_t].append(x)
        #             state['t_coverage_idx'][tmp_t] = (
        #                 state['t_coverage_idx'][las_t].intersection(
        #                     state['t_coverage_idx'][(x,)]))
        #             state['t_coverage'][tmp_t] = (
        #                 float(len(state['t_coverage_idx'][tmp_t])) /
        #                 coverage_data.shape[0])
        #             t_idx = np.array(list(state['t_idx'][las_t]))
        #             #
        #             # print(las_t,t_idx)
        #             t_data = data[t_idx]
        #             present = np.where(t_data[:, x] == 1)[0]
        #             state['t_idx'][tmp_t] = set(t_idx[present])
        #             idx_list = list(state['t_idx'][tmp_t])
        #             state['t_nsamples'][tmp_t] = float(len(idx_list))
        #             state['t_positives'][tmp_t] = np.sum(
        #                 state['labels'][idx_list])
        # for f in all_features:
        #     for t in previous_best:

        #         if f not in t:
        #             continue
        #         # if len(t) == 1:
        #         #     continue
        #         index = t.index(f)
        #         new_t = t[:index] + t[index+1:]

                # sample_fns = AnchorBaseBeam.get_sample_fns(sample_fn, [new_t], state)
                # sample_fns[0](batch_size)

                # tmp_t = ()
                # las_t = ()
                # flag1 = False
                # for x in new_t:
                #     las_t = copy.deepcopy(tmp_t)
                #     tmp_t = normalize_tuple(tmp_t + (x, ))
                #     if(len(tmp_t) > 1):
                #         state['t_order'][tmp_t] = copy.deepcopy(state['t_order'][las_t])
                #         state['t_order'][tmp_t].append(x)
                #         state['t_coverage_idx'][tmp_t] = (
                #             state['t_coverage_idx'][las_t].intersection(
                #                 state['t_coverage_idx'][(x,)]))
                #         state['t_coverage'][tmp_t] = (
                #             float(len(state['t_coverage_idx'][tmp_t])) /
                #             coverage_data.shape[0])
                #         t_idx = np.array(list(state['t_idx'][las_t]))
                #         t_data = data[t_idx]
                #         present = np.where(t_data[:, x] == 1)[0]
                #         state['t_idx'][tmp_t] = set(t_idx[present])
                #         idx_list = list(state['t_idx'][tmp_t])
                #         state['t_nsamples'][tmp_t] = float(len(idx_list))
                #         state['t_positives'][tmp_t] = np.sum(
                #             state['labels'][idx_list])
                #         print(idx_list)
                # mean = state['t_positives'][t] / state['t_nsamples'][t]
                # new_mean = state['t_positives'][tmp_t] / state['t_nsamples'][tmp_t]
                # print(tmp_t,new_t)
                # print(mean,new_mean)
                # if(mean < new_mean + delta):
                # if(mapping[f] != mapping1[f] or mean < new_mean + delta):
                # if(mapping[f] not in mapping1):
                #     print("delete!,now:",new_t)
                #     current_size -= 1
                #     previous_best.remove(t)
                #     previous_best.append(new_t)

        return previous_best,current_size
    @staticmethod
    def make_tuples(previous_best, state):
        # alters state, computes support for new tuples
        normalize_tuple = lambda x: tuple(sorted(set(x)))  # noqa
        all_features = range(state['n_features'])
        coverage_data = state['coverage_data']
        current_idx = state['current_idx']
        data = state['data'][:current_idx]
        labels = state['labels'][:current_idx]
        if len(previous_best) == 0:
            tuples = [(x, ) for x in all_features]
            for x in tuples:
                pres = data[:, x[0]].nonzero()[0]
                # NEW
                state['t_idx'][x] = set(pres)
                state['t_nsamples'][x] = float(len(pres))
                state['t_positives'][x] = float(labels[pres].sum())
                state['t_order'][x].append(x[0])
                # NEW
                state['t_coverage_idx'][x] = set(
                    coverage_data[:, x[0]].nonzero()[0])
                state['t_coverage'][x] = (
                    float(len(state['t_coverage_idx'][x])) /
                    coverage_data.shape[0])
            return tuples
        new_tuples = set()
        for f in all_features:
            for t in previous_best:
                new_t = normalize_tuple(t + (f, ))
                if len(new_t) != len(t) + 1:
                    continue
                if new_t not in new_tuples:
                    new_tuples.add(new_t)
                    state['t_order'][new_t] = copy.deepcopy(state['t_order'][t])
                    state['t_order'][new_t].append(f)
                    state['t_coverage_idx'][new_t] = (
                        state['t_coverage_idx'][t].intersection(
                            state['t_coverage_idx'][(f,)]))
                    state['t_coverage'][new_t] = (
                        float(len(state['t_coverage_idx'][new_t])) /
                        coverage_data.shape[0])
                    t_idx = np.array(list(state['t_idx'][t]))
                    t_data = state['data'][t_idx]
                    present = np.where(t_data[:, f] == 1)[0]
                    state['t_idx'][new_t] = set(t_idx[present])
                    idx_list = list(state['t_idx'][new_t])
                    state['t_nsamples'][new_t] = float(len(idx_list))
                    state['t_positives'][new_t] = np.sum(
                        state['labels'][idx_list])
        return list(new_tuples)

    @staticmethod
    def get_sample_fns(sample_fn, tuples, state):
        # each sample fn returns number of positives
        sample_fns = []
        def complete_sample_fn(t, n):
            raw_data, data, labels = sample_fn(list(t), n)
            current_idx = state['current_idx']
            # idxs = range(state['data'].shape[0], state['data'].shape[0] + n)
            idxs = range(current_idx, current_idx + n)

            if '<U' in str(raw_data.dtype):
                # String types: make sure both string types are of maximum length
                # to avoid string truncation. E.g., '<U308', '<U290' -> '<U308'
                max_dtype = max(str(state['raw_data'].dtype), str(raw_data.dtype))
                state['raw_data'] = state['raw_data'].astype(max_dtype)
                raw_data = raw_data.astype(max_dtype)

            state['t_idx'][t].update(idxs)
            state['t_nsamples'][t] += n
            state['t_positives'][t] += labels.sum()
            state['data'][idxs] = data
            state['raw_data'][idxs] = raw_data
            state['labels'][idxs] = labels
            state['current_idx'] += n
            if state['current_idx'] >= state['data'].shape[0] - max(1000, n):
                prealloc_size = state['prealloc_size']
                current_idx = data.shape[0]
                state['data'] = np.vstack(
                    (state['data'],
                     np.zeros((prealloc_size, data.shape[1]), data.dtype)))
                state['raw_data'] = np.vstack(
                    (state['raw_data'],
                     np.zeros((prealloc_size, raw_data.shape[1]),
                              raw_data.dtype)))
                state['labels'] = np.hstack(
                    (state['labels'],
                     np.zeros(prealloc_size, labels.dtype)))
            # This can be really slow
            # state['data'] = np.vstack((state['data'], data))
            # state['raw_data'] = np.vstack((state['raw_data'], raw_data))
            # state['labels'] = np.hstack((state['labels'], labels))
            return labels.sum()
        for t in tuples:
            sample_fns.append(lambda n, t=t: complete_sample_fn(t, n))
        return sample_fns


    @staticmethod
    def get_initial_statistics(tuples, state):
        stats = {
            'n_samples': [],
            'positives': []
        }
        for t in tuples:
            stats['n_samples'].append(state['t_nsamples'][t])
            stats['positives'].append(state['t_positives'][t])
        return stats

    @staticmethod
    def get_anchor_from_tuple(t, state):
        # TODO: This is wrong, some of the intermediate anchors may not exist.
        anchor = {'feature': [], 'mean': [], 'precision': [],
                  'coverage': [], 'examples': [], 'all_precision': 0}
        anchor['num_preds'] = state['data'].shape[0]
        normalize_tuple = lambda x: tuple(sorted(set(x)))  # noqa
        current_t = tuple()
        for f in state['t_order'][t]:
            current_t = normalize_tuple(current_t + (f,))

            if(state['t_nsamples'][current_t] > 0):
                mean = (state['t_positives'][current_t] /
                    state['t_nsamples'][current_t])
            else:
                mean = 0.0
            anchor['feature'].append(f)
            anchor['mean'].append(mean)
            # print(current_t,mean,state['t_order'][t])
            anchor['precision'].append(mean)
            anchor['coverage'].append(state['t_coverage'][current_t])
            raw_idx = list(state['t_idx'][current_t])
            raw_data = state['raw_data'][raw_idx]
            covered_true = (
                state['raw_data'][raw_idx][state['labels'][raw_idx] == 1])
            covered_false = (
                state['raw_data'][raw_idx][state['labels'][raw_idx] == 0])
            exs = {}
            exs['covered'] = matrix_subset(raw_data, 10)
            exs['covered_true'] = matrix_subset(covered_true, 10)
            exs['covered_false'] = matrix_subset(covered_false, 10)
            exs['uncovered_true'] = np.array([])
            exs['uncovered_false'] = np.array([])
            anchor['examples'].append(exs)
        return anchor

    @staticmethod
    def anchor_beam(sample_fn, delta=0.05, epsilon=0.1, batch_size=10,
                    min_shared_samples=0, desired_confidence=1, beam_size=1,
                    verbose=False, epsilon_stop=0.05, min_samples_start=0,
                    max_anchor_size=None, verbose_every=1,
                    stop_on_first=False, coverage_samples=12545,ustate={},mapping={},mapping1={},pmid_threshold=0.9,flag=False,
                    prune=True, prune_delta=0.05, prune_batch_size=100,
                    prune_max_samples_per_candidate=100,
                    prune_max_samples_total=None, prune_min_predicates=1):
        # prune_max_samples_total is accepted for legacy callers and ignored.
        if prune:
            anchor_pruning.validate_pruning_options(
                desired_confidence, prune_delta, prune_batch_size,
                prune_max_samples_per_candidate, prune_max_samples_total,
                prune_min_predicates)
        anchor = {'feature': [], 'mean': [], 'precision': [],
                  'coverage': [], 'examples': [], 'all_precision': 0}
        _, coverage_data, _ = sample_fn([], coverage_samples, compute_labels=False)
        raw_data, data, labels = sample_fn([], max(1, min_samples_start))
        mean = labels.mean()
        beta = np.log(1. / delta)
        lb = AnchorBaseBeam.dlow_bernoulli(mean, beta / data.shape[0])
        while mean > desired_confidence and lb < desired_confidence - epsilon:
            nraw_data, ndata, nlabels = sample_fn([], batch_size)
            data = np.vstack((data, ndata))
            raw_data = np.vstack((raw_data, nraw_data))
            labels = np.hstack((labels, nlabels))
            mean = labels.mean()
            lb = AnchorBaseBeam.dlow_bernoulli(mean, beta / data.shape[0])
        if lb > desired_confidence:
            anchor['num_preds'] = data.shape[0]
            anchor['all_precision'] = mean
            if prune:
                anchor['prune_info'] = anchor_pruning.skipped_pruning_info(
                    anchor, 'empty_rule')
            # Keep the same (explanation, memory) interface as every other path.
            # An empty rule supplies no predicates to transfer to another input.
            return anchor, [0, 0, {0: []}, mapping1, []]
        prealloc_size = batch_size * 10000
        current_idx = data.shape[0]
        mid_result_tuple = []
        data = np.vstack((data, np.zeros((prealloc_size, data.shape[1]),
                                         data.dtype)))
        raw_data = np.vstack(
            (raw_data, np.zeros((prealloc_size, raw_data.shape[1]),
                                raw_data.dtype)))
        labels = np.hstack((labels, np.zeros(prealloc_size, labels.dtype)))
        n_features = data.shape[1]
        state = {'t_idx': collections.defaultdict(lambda: set()),
                't_nsamples': collections.defaultdict(lambda: 0.),
                't_positives': collections.defaultdict(lambda: 0.),
                'data': data,
                'prealloc_size': prealloc_size,
                'raw_data': raw_data,
                'labels': labels,
                'current_idx': current_idx,
                'n_features': n_features,
                't_coverage_idx': collections.defaultdict(lambda: set()),
                't_coverage': collections.defaultdict(lambda: 0.),
                'coverage_data': coverage_data,
                't_order': collections.defaultdict(lambda: list())
                }
        current_size = 1
        best_of_size = {0: []}
        best_coverage = -1
        mid_result_cov = -1
        best_tuple = ()
        Num_after_delete = 0
        t = 1
        stop_now = False
        # Failed/empty searches may have no reusable intermediate candidates.
        if flag and len(ustate) > 4 and ustate[4]:
            # state=ustate[0].copy()
            # print("features:",n_features)
            # print("features:",ustate[0]['n_features'])
            current_size = len(ustate[4])
            best_of_size = copy.deepcopy(ustate[4])
            print(current_size)
            print(ustate[4])
            print(mapping)
            print("before:",best_of_size[current_size - 1])
            normalize_tuple = lambda x: tuple(sorted(set(x)))
            for i in range(current_size):
                if(i != current_size - 1):
                    continue
                newtuples=set()
                for id in range(len(best_of_size[i])):
                    newset=()
                    existfeature=[]
                    if(mapping == {}):
                        print(ustate[3])
                        print(mapping1)
                        for k in range(len(mapping1)):
                            for j in best_of_size[i][id]:
                                # print(j,k)
                                # print(ustate[3][j],mapping[k])
                                if(ustate[3][j] == mapping1[k]):
                                    newset=normalize_tuple(newset+(k,))
                                    break
                        # for j in best_of_size[i][id]:
                        #     if j in ustate[3].keys():
                        #         if ustate[3][j] not in existfeature:
                        #             newset=normalize_tuple(newset+(ustate[3][j],))
                        #             existfeature.append(ustate[3][j])
                    else:
                        for j in best_of_size[i][id]:
                            for new_k in mapping[j]:
                                if new_k not in existfeature:
                                    newset=normalize_tuple(newset+(new_k,))
                                    existfeature.append(new_k)
                        # for k in range(len(mapping)):
                        #     for j in best_of_size[i][id]:
                        #         # print(j,k)
                        #         # print(ustate[3][j],mapping[k])
                        #         if(ustate[3][j] == mapping[k]):
                        #             newset=normalize_tuple(newset+(k,))
                        #             break
                    newtuples.add(newset)
                best_of_size[i]=list(copy.deepcopy(newtuples))
            print("changed:",best_of_size[current_size - 1])
            maxlen = 0
            newlist = []
            for x in best_of_size[current_size - 1]:
                maxlen = max(maxlen, len(x))
            for x in best_of_size[current_size - 1]:
                if(len(x) == maxlen):
                    newlist.append(x)
            current_size = maxlen + 1
            for i in range(current_size):
                best_of_size[i] = newlist[:i]
            best_of_size[current_size - 1] = newlist
            print("GetLongest:",best_of_size[current_size - 1])


            # best_tuples, current_size= AnchorBaseBeam.ReduceBestTuples(sample_fn, best_of_size[current_size - 1], state, current_size, mapping=mapping, mapping1=ustate[3])
            data=state['data']
            Num_after_delete = len(best_of_size[current_size - 1][0])
            # if(current_size > 1):
            #     best_of_size[current_size - 1] = best_tuples
            # else:
            #     best_of_size[current_size - 1] = []
            normalize_tuple = lambda x: tuple(sorted(set(x)))  # noqa
            coverage_data = state['coverage_data']
            all_features = range(state['n_features'])
            # print("current_idx:",current_idx)
            sample_fns = AnchorBaseBeam.get_sample_fns(sample_fn, best_of_size[current_size - 1],
                                                       state)

            for i in range(len(best_of_size[current_size - 1])):
                sample_fns[i](batch_size)
            # print tuples, beam_size
            for i, t in zip(range(len(best_of_size[current_size - 1])), best_of_size[current_size - 1]):
                if(len(t) == 0):
                    break
                # I can choose at most (beam_size - 1) tuples at each step,
                # and there are at most n_feature steps
                beta = np.log(1. /
                              (delta / (1 + (beam_size - 1) * n_features)))
                # beta = np.log(1. / delta)
                # if state['t_nsamples'][t] == 0:
                #     mean = 1
                # else:
                mean = state['t_positives'][t] / state['t_nsamples'][t]
                lb = AnchorBaseBeam.dlow_bernoulli(
                    mean, beta / state['t_nsamples'][t])
                ub = AnchorBaseBeam.dup_bernoulli(
                    mean, beta / state['t_nsamples'][t])
                coverage = state['t_coverage'][t]
                print("mean:",mean, lb, ub, state['t_nsamples'][t])

                while ((mean >= desired_confidence and
                       lb < desired_confidence - epsilon_stop) or
                       (mean < desired_confidence and
                        ub >= desired_confidence + epsilon_stop)):
                    sample_fns[i](batch_size)
                    mean = state['t_positives'][t] / state['t_nsamples'][t]
                    lb = AnchorBaseBeam.dlow_bernoulli(
                        mean, beta / state['t_nsamples'][t])
                    ub = AnchorBaseBeam.dup_bernoulli(
                        mean, beta / state['t_nsamples'][t])
                print("mean:",mean, lb, ub, state['t_nsamples'][t])
                if mean >= desired_confidence and lb > desired_confidence - epsilon_stop:
                    if coverage > best_coverage:
                        best_coverage = coverage
                        best_tuple = t
                    stop_now = True

            current_idx = state['current_idx']
            data = state['data'][:current_idx]
            labels = state['labels'][:current_idx]
            if(len(best_of_size[current_size - 1])>0):
                for f in all_features:
                    x = (f, )
                    # sample_fns = AnchorBaseBeam.get_sample_fns(sample_fn, [x], state)
                    # sample_fns[0](batch_size)
                    pres = data[:, x[0]].nonzero()[0]
                    # NEW
                    state['t_idx'][x] = set(pres)
                    state['t_nsamples'][x] = float(len(pres))
                    state['t_positives'][x] = float(labels[pres].sum())
                    state['t_order'][x].append(x[0])
                    # NEW
                    state['t_coverage_idx'][x] = set(
                        coverage_data[:, x[0]].nonzero()[0])
                    state['t_coverage'][x] = (
                        float(len(state['t_coverage_idx'][x])) /
                        coverage_data.shape[0])

            print("Data Shape:", data.shape)

            for t in best_of_size[current_size - 1]:
                tmp_t = ()
                las_t = ()
                for x in t:
                    las_t = copy.deepcopy(tmp_t)
                    tmp_t = normalize_tuple(tmp_t + (x, ))
                    if(len(tmp_t) > 1):
                        state['t_order'][tmp_t] = copy.deepcopy(state['t_order'][las_t])
                        state['t_order'][tmp_t].append(x)
                        state['t_coverage_idx'][tmp_t] = (
                            state['t_coverage_idx'][las_t].intersection(
                                state['t_coverage_idx'][(x,)]))
                        state['t_coverage'][tmp_t] = (
                            float(len(state['t_coverage_idx'][tmp_t])) /
                            coverage_data.shape[0])
                        t_idx = np.array(list(state['t_idx'][las_t]))
                        #
                        # print(las_t,t_idx)
                        t_data = data[t_idx]
                        present = np.where(t_data[:, x] == 1)[0]
                        state['t_idx'][tmp_t] = set(t_idx[present])
                        idx_list = list(state['t_idx'][tmp_t])
                        state['t_nsamples'][tmp_t] = float(len(idx_list))
                        state['t_positives'][tmp_t] = np.sum(
                            state['labels'][idx_list])

        if max_anchor_size is None:
            max_anchor_size = n_features
        while current_size <= max_anchor_size and stop_now == False:
            # print(best_of_size[current_size - 1])
            tuples = AnchorBaseBeam.make_tuples(
                best_of_size[current_size - 1], state)
            tuples = [x for x in tuples
                      if state['t_coverage'][x] > best_coverage]
            if len(tuples) == 0:
                break
            print(tuples)
            sample_fns = AnchorBaseBeam.get_sample_fns(sample_fn, tuples,
                                                       state)
            initial_stats = AnchorBaseBeam.get_initial_statistics(tuples,
                                                                  state)
            # print tuples, beam_size
            chosen_tuples = AnchorBaseBeam.lucb(
                sample_fns, initial_stats, epsilon, delta, batch_size,
                min(beam_size, len(tuples)),
                verbose=verbose, verbose_every=verbose_every)
            best_of_size[current_size] = [tuples[x] for x in chosen_tuples]
            if verbose:
                print('Best of size ', current_size, ':')
            # print state['data'].shape[0]
            stop_this = False
            for i, t in zip(chosen_tuples, best_of_size[current_size]):
                # I can choose at most (beam_size - 1) tuples at each step,
                # and there are at most n_feature steps
                beta = np.log(1. /
                              (delta / (1 + (beam_size - 1) * n_features)))
                # beta = np.log(1. / delta)
                # if state['t_nsamples'][t] == 0:
                #     mean = 1
                # else:
                mean = state['t_positives'][t] / state['t_nsamples'][t]
                lb = AnchorBaseBeam.dlow_bernoulli(
                    mean, beta / state['t_nsamples'][t])
                ub = AnchorBaseBeam.dup_bernoulli(
                    mean, beta / state['t_nsamples'][t])
                coverage = state['t_coverage'][t]
                if verbose:
                    print(i, mean, lb, ub)
                while ((mean >= desired_confidence and
                       lb < desired_confidence - epsilon_stop) or
                       (mean < desired_confidence and
                        ub >= desired_confidence + epsilon_stop)):
                    # print mean, lb, state['t_nsamples'][t]
                    sample_fns[i](batch_size)
                    mean = state['t_positives'][t] / state['t_nsamples'][t]
                    lb = AnchorBaseBeam.dlow_bernoulli(
                        mean, beta / state['t_nsamples'][t])
                    ub = AnchorBaseBeam.dup_bernoulli(
                        mean, beta / state['t_nsamples'][t])
                if verbose:
                    print('%s mean = %.2f lb = %.2f ub = %.2f coverage: %.2f n: %d' % (t, mean, lb, ub, coverage, state['t_nsamples'][t]))
                if mean >= desired_confidence and lb > desired_confidence - epsilon_stop:
                    if verbose:
                        print('Found eligible anchor ', t, 'Coverage:',
                              coverage, 'Is best?', coverage > best_coverage)
                    if coverage > best_coverage:
                        best_coverage = coverage
                        best_tuple = t
                        if best_coverage == 1 or stop_on_first:
                            stop_this = True

                if mean >= pmid_threshold and lb > pmid_threshold - epsilon_stop:
                    if coverage > mid_result_cov:
                        mid_result_cov = coverage
                        mid_result_tuple = best_of_size
            if stop_this:
                break
            current_size += 1
        print("Now Size:", current_size)
        print("Max Size:", max_anchor_size)
        print("Stop Flag:", stop_now)
        found_eligible_anchor = best_tuple != ()
        if best_tuple == ():
            # Could not find an anchor, will now choose the highest precision
            # amongst the top K from every round
            if verbose:
                print('Could not find an anchor, now doing best of each size')
            tuples = []
            for i in range(0, current_size):
                tuples.extend(best_of_size[i])
            # tuples = best_of_size[current_size - 1]
            sample_fns = AnchorBaseBeam.get_sample_fns(sample_fn, tuples,
                                                       state)
            initial_stats = AnchorBaseBeam.get_initial_statistics(tuples,
                                                                  state)
            # print tuples, beam_size
            chosen_tuples = AnchorBaseBeam.lucb(
                sample_fns, initial_stats, epsilon, delta, batch_size,
                1, verbose=verbose)
            best_tuple = tuples[chosen_tuples[0]]
        explanation = AnchorBaseBeam.get_anchor_from_tuple(best_tuple, state)
        if prune:
            # The old num_preds field includes preallocated (unused) rows.
            # For pruning diagnostics count actual labeled search samples.
            explanation['num_preds'] = state['current_idx']
            if found_eligible_anchor:
                explanation, prune_info = anchor_pruning.prune_final_anchor(
                    sample_fn, explanation, coverage_data, desired_confidence,
                    delta=prune_delta, batch_size=prune_batch_size,
                    max_samples_per_candidate=prune_max_samples_per_candidate,
                    max_samples_total=prune_max_samples_total,
                    min_predicates=prune_min_predicates)
            else:
                prune_info = anchor_pruning.skipped_pruning_info(
                    explanation, 'fallback_not_eligible')
            explanation['prune_info'] = prune_info
        # Pruning changes the returned explanation only, not memory candidates.
        return explanation,[Num_after_delete,current_size,best_of_size,mapping1,mid_result_tuple]
